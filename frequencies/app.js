(function () {
	"use strict";

	var ROOT = "/frequencies/";
	var CLASSES = [["E", "Extra"], ["A", "Advanced"], ["G", "General"], ["T", "Technician"]];
	var EPS = 1e-7;

	// ---------- model ----------

	function mkUse(a, band) {
		var u = typeof a[1] === "number"
			? { lo: a[0], hi: a[1], name: a[2], mode: a[3], note: a[4] }
			: { lo: a[0], hi: a[0], name: a[1], mode: a[2], note: a[3] };
		u.band = band;
		u.range = u.hi > u.lo;
		u.key = u.range ? key(u.lo) + "-" + key(u.hi) : key(u.lo);
		return u;
	}

	var ALLBANDS = [], USES = [], SEGS = [], BYID = {};
	BANDS.forEach(function (b) {
		b.ham = true;
		b.segs = b.seg.map(function (s) {
			var o = { lo: s[0], hi: s[1], cls: s[2], modes: s[3], tech: s[4], band: b };
			o.key = key(o.lo) + "-" + key(o.hi);
			o.uses = [];
			SEGS.push(o);
			return o;
		});
		b.uses = b.use.map(function (a) { return mkUse(a, b); });
		b.uses.forEach(function (u) {
			var s = segAt(b, u.lo);
			if (s) s.uses.push(u);
			else (b.loose = b.loose || []).push(u);
		});
		ALLBANDS.push(b);
	});
	LISTEN.forEach(function (b) {
		b.ham = false;
		b.group = "Listen";
		b.segs = [];
		b.uses = b.use.map(function (a) { return mkUse(a, b); });
		b.loose = b.uses;
		ALLBANDS.push(b);
	});
	ALLBANDS.forEach(function (b) {
		BYID[b.id.toLowerCase()] = b;
		b.uses.sort(function (x, y) { return x.lo - y.lo || x.hi - y.hi; });
		b.segs.forEach(function (s) { s.uses.sort(function (x, y) { return x.lo - y.lo || x.hi - y.hi; }); });
		USES.push.apply(USES, b.uses);
	});

	function segAt(b, f) {
		for (var i = 0; i < b.segs.length; i++) {
			var s = b.segs[i];
			if (f >= s.lo - EPS && (f < s.hi - EPS || (f <= s.hi + EPS && !b.segs.some(function (t) { return t !== s && Math.abs(t.lo - s.hi) < EPS; })))) return s;
		}
		return null;
	}
	function hamBandAt(f) {
		for (var i = 0; i < BANDS.length; i++) {
			var b = BANDS[i];
			if (f >= b.lo - EPS && f <= b.hi + EPS && segAt(b, f)) return b;
		}
		return null;
	}
	function hamBandNear(f) {
		for (var i = 0; i < BANDS.length; i++) if (f >= BANDS[i].lo - EPS && f <= BANDS[i].hi + EPS) return BANDS[i];
		return null;
	}

	// ---------- numbers ----------

	function trim(n, min) {
		var s = n.toFixed(6).replace(/0+$/, "").replace(/\.$/, "");
		var d = (s.split(".")[1] || "").length;
		if (d < min) s = n.toFixed(min);
		return s;
	}
	function key(f) { return trim(f, f < 1000 ? 3 : 0); }
	function show(f) {
		if (f < 1) return trim(f * 1000, 0) + " kHz";
		if (f >= 10000) return trim(f / 1000, 3) + " GHz";
		return trim(f, f < 1000 ? 3 : 0) + " MHz";
	}
	function showRange(lo, hi) {
		if (hi < 1) return trim(lo * 1000, 0) + "–" + trim(hi * 1000, 0) + " kHz";
		if (lo >= 10000) return trim(lo / 1000, 2) + "–" + trim(hi / 1000, 2) + " GHz";
		var m = lo < 1000 ? 3 : 0;
		return trim(lo, m) + "–" + trim(hi, m) + " MHz";
	}
	function short(f) { // compact, for the list
		if (f < 1) return trim(f * 1000, 1);
		if (f >= 10000) return trim(f / 1000, 3);
		return trim(f, f < 1000 ? 3 : 0);
	}

	function num(s) {
		var m = /^(\d*)((?:\.\d*)*)$/.exec(s);
		if (!m || s === "" || s === ".") return NaN;
		var frac = m[2].replace(/\./g, "");
		return parseFloat((m[1] || "0") + (frac ? "." + frac : ""));
	}
	function score(f) {
		if (!(f > 0)) return -1;
		if (hamBandAt(f)) return 3;
		if (USES.some(function (u) { return !u.range && Math.abs(u.lo - f) < EPS; })) return 2;
		if (USES.some(function (u) { return u.range && f >= u.lo && f <= u.hi; })) return 1;
		return 0;
	}
	// Returns MHz, or NaN.
	function parseFreq(s) {
		s = s.toLowerCase().replace(/[\s,_]/g, "");
		var m = /^([\d.]+)(hz|khz|k|mhz|m|ghz|g)?$/.exec(s);
		if (!m) return NaN;
		var n = num(m[1]);
		if (!(n > 0)) return NaN;
		switch (m[2]) {
			case "hz": return n / 1e6;
			case "k": case "khz": return n / 1000;
			case "g": case "ghz": return n * 1000;
			case "m": case "mhz": return n;
		}
		if (/\./.test(m[1])) return n;
		var asK = n / 1000, asM = n, sk = score(asK), sm = score(asM);
		if (sk !== sm) return sk > sm ? asK : asM;
		return n >= 1800 ? asK : asM;
	}

	// ---------- routing ----------

	function route(p) {
		p = decodeURIComponent(p || "").replace(/^\/+|\/+$/g, "");
		if (!p) return { kind: "home" };
		var lp = p.toLowerCase();
		if (BYID[lp]) return { kind: "band", band: BYID[lp] };
		if (BYID[lp + "m"]) return { kind: "band", band: BYID[lp + "m"] };
		if (MODES[lp]) return { kind: "mode", mode: lp };
		var r = /^([\d.]+[a-z]*)-([\d.]+[a-z]*)$/i.exec(p);
		if (r) {
			var lo = parseFreq(r[1]), hi = parseFreq(r[2]);
			if (lo > 0 && hi > lo) return { kind: "range", lo: lo, hi: hi };
		}
		var f = parseFreq(p);
		if (f > 0) return { kind: "freq", f: f };
		return { kind: "none", text: p };
	}
	function pathOf(r) {
		switch (r.kind) {
			case "band": return ROOT + r.band.id;
			case "mode": return ROOT + r.mode;
			case "range": return ROOT + key(r.lo) + "-" + key(r.hi);
			case "freq": return ROOT + key(r.f);
		}
		return ROOT;
	}
	function current() {
		var p = location.pathname.indexOf(ROOT) === 0 ? location.pathname.slice(ROOT.length) : "";
		if (!p && location.search.length > 1) p = location.search.slice(1);
		if (!p && location.hash.length > 1) p = location.hash.slice(1);
		return route(p);
	}

	// ---------- html helpers ----------

	function esc(s) {
		return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) {
			return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c];
		});
	}
	function link(href, text) { return '<a href="' + esc(href) + '" data-nav>' + text + "</a>"; }
	function ext(href, text) {
		if (href.charAt(0) === "/") return '<a href="' + esc(href) + '">' + esc(text) + "</a>";
		return '<a href="' + esc(href) + '" rel="noopener">' + esc(text) + "</a>";
	}
	function chips(cls) {
		return '<span class="cls" title="' + CLASSES.filter(function (c) { return cls.indexOf(c[0]) >= 0; }).map(function (c) { return c[1]; }).join(", ") + '">' +
			CLASSES.map(function (c) { return "<b" + (cls.indexOf(c[0]) >= 0 ? ' class="y"' : "") + ">" + c[0] + "</b>"; }).join("") + "</span>";
	}
	function useHref(u) { return ROOT + u.key; }
	function segHref(s) { return ROOT + s.key; }
	function useLabel(u) { return u.range ? showRange(u.lo, u.hi) : show(u.lo); }
	function modeName(k) { return MODES[k] ? MODES[k].name : k; }
	var USB_DATA = { ft8: 1, ft4: 1, js8: 1, wspr: 1, jtty: 1, psk: 1, freedv: 1, msk144: 1, q65: 1, winlink: 1, dsstv: 1 };
	function signalSide(f) {
		var data = USES.some(function (u) { return !u.range && Math.abs(u.lo - f) < EPS && USB_DATA[u.mode]; });
		return data ? "USB" : sideband(f);
	}
	function sideband(f) {
		if (f >= 5.3 && f <= 5.41) return "USB";
		return f < 10 ? "LSB" : "USB";
	}

	// ---------- categories ----------

	var CAT = {};
	[["digital", "ft8 ft4 js8 wspr jtty psk rtty msk144 q65 winlink packet aprs dsstv"],
	 ["voice", "ssb am fm repeater dv freedv nets sstv"],
	 ["cw", "cw qrp beacon ncdxf dx contest weak microwave"],
	 ["space", "sat iss eme"],
	 ["other", "atv mesh meshtastic experimental rc lf"]].forEach(function (g) {
		g[1].split(" ").forEach(function (k) { CAT[k] = g[0]; });
	});
	function cat(mode) { return MODES[mode] && MODES[mode].rx ? "listen" : CAT[mode] || "other"; }
	var CAT_NAMES = [["digital", "Digital"], ["voice", "Voice and image"], ["cw", "CW, beacons, weak signal"], ["space", "Space"], ["other", "Other"], ["listen", "Listen only"]];
	function dot(u) { return '<i class="dot k-' + cat(u.mode) + (u.range ? " range" : "") + '"></i>'; }
	function segShort(s) {
		var k = segKind(s);
		if (s.band.id === "60m") return /9\.15/.test(s.modes) ? "USB, CW, data · 9.15 W" : "USB, CW, data · 100 W";
		return { data: "CW · RTTY · data", phone: "CW · phone · image", all: "All modes", cw: s.modes }[k];
	}
	// 144.050–144.100 -> 144.050–.100
	function compactRange(lo, hi) {
		var a = short(lo), b = short(hi);
		var ia = a.split("."), ib = b.split(".");
		if (ia.length === 2 && ib.length === 2 && ia[0] === ib[0]) return a + "–." + ib[1];
		return a + "–" + b;
	}

	// ---------- list ----------

	var listEl = document.getElementById("list");

	function buildList() {
		var html = "", group = "";
		ALLBANDS.forEach(function (b) {
			if (b.group !== group) {
				group = b.group;
				html += '<div class="grp">' + esc(group === "Listen" ? "Listen (no license needed)" : group) + "</div>";
			}
			html += '<div class="band" data-band="' + esc(b.id) + '">';
			html += '<a class="b" href="' + ROOT + esc(b.id) + '" data-nav data-text="' + esc(b.name + " " + b.id) + '"><span class="n">' + esc(b.name) + '</span><span class="r">' + (b.ham ? showRange(b.lo, b.hi) : "") + "</span></a>";
			html += '<div class="kids">';
			b.segs.forEach(function (s) {
				html += '<a class="s" href="' + segHref(s) + '" data-nav data-text="" title="' + esc(showRange(s.lo, s.hi) + " · " + s.modes) + '">' + chips(s.cls) + '<span class="f">' + compactRange(s.lo, s.hi) + '</span><span class="n">' + esc(segShort(s)) + "</span></a>";
				s.uses.forEach(function (u) { html += useRow(u, ""); });
			});
			(b.loose || []).forEach(function (u) { html += useRow(u, " top"); });
			html += "</div></div>";
		});
		listEl.innerHTML = html;
	}
	function useRow(u, extra) {
		var text = u.name + " " + modeName(u.mode) + " " + u.mode + " " + key(u.lo);
		return '<a class="u' + extra + '" href="' + useHref(u) + '" data-nav data-text="' + esc(text) + '" title="' + esc(u.name) + '">' + dot(u) + '<span class="f">' + (u.range ? compactRange(u.lo, u.hi) : short(u.lo)) + '</span><span class="n">' + esc(u.name) + "</span></a>";
	}

	function markList(r) {
		var href = pathOf(r);
		var band = r.band || (r.kind === "freq" && (hamBandNear(r.f) || listenBandFor(r.f))) || (r.kind === "range" && (hamBandNear(r.lo) || listenBandFor(r.lo)));
		Array.prototype.forEach.call(listEl.querySelectorAll(".band"), function (el) {
			el.classList.toggle("open", !!band && el.getAttribute("data-band") === band.id);
		});
		var on = null;
		Array.prototype.forEach.call(listEl.querySelectorAll("a"), function (a) {
			var hit = a.getAttribute("href") === href;
			a.classList.toggle("on", hit);
			if (hit && !on && a.offsetParent) on = a;
		});
		if (on) {
			var lr = listEl.getBoundingClientRect(), ar = on.getBoundingClientRect();
			if (ar.top < lr.top || ar.bottom > lr.bottom) listEl.scrollTop += ar.top - lr.top - lr.height / 3;
		}
	}
	function listenBandFor(f) {
		var u = USES.filter(function (u) { return !u.band.ham && f >= u.lo - EPS && f <= u.hi + EPS; })[0];
		return u ? u.band : null;
	}

	function filterList(text) {
		var words = text.toLowerCase().split(/\s+/).filter(Boolean);
		listEl.classList.toggle("filter", words.length > 0);
		if (!words.length) return;
		Array.prototype.forEach.call(listEl.querySelectorAll(".band"), function (el) {
			var any = false;
			var bandText = el.querySelector("a.b").getAttribute("data-text").toLowerCase();
			var bandHit = words.every(function (w) { return bandText.indexOf(w) >= 0; });
			Array.prototype.forEach.call(el.querySelectorAll(".kids a"), function (a) {
				var t = a.getAttribute("data-text").toLowerCase();
				var hit = !!t && words.every(function (w) { return t.indexOf(w) >= 0; });
				a.classList.toggle("hit", hit);
				any = any || hit;
			});
			el.classList.toggle("hit", any || bandHit);
		});
	}

	// ---------- diagram ----------

	var W = 600;
	function fitWidth() {
		var cs = getComputedStyle(main);
		var w = main.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight) - 8;
		W = Math.round(Math.max(280, Math.min(600, w || 600)));
	}

	function segKind(s) {
		if (/phone/i.test(s.modes) && /data/i.test(s.modes)) return "all";
		if (/phone/i.test(s.modes)) return "phone";
		if (/data/i.test(s.modes)) return "data";
		return "cw";
	}
	function niceStep(span) {
		var raw = span / 6, p = Math.pow(10, Math.floor(Math.log10(raw)));
		var m = raw / p;
		return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
	}
	function tickLabel(f, step) {
		if (f < 1) return trim(f * 1000, step * 1000 < 1 ? 1 : 0);
		if (f >= 10000) return trim(f / 1000, step / 1000 < 0.01 ? 3 : 2);
		var d = Math.max(0, Math.min(4, -Math.floor(Math.log10(step) + 1e-9)));
		return f.toFixed(d);
	}
	function unitFor(lo) { return lo < 1 ? "kHz" : lo >= 10000 ? "GHz" : "MHz"; }
	function title(s) { return "<title>" + esc(s) + "</title>"; }

	// Lanes for ranges so overlapping ones stack.
	function lanes(items, x) {
		var ends = [];
		return items.map(function (u) {
			var a = x(u.lo), i = 0;
			while (i < ends.length && ends[i] > a + 0.5) i++;
			ends[i] = x(u.hi);
			return i;
		});
	}

	// opts: { hl: [lo, hi] highlight, mark: [lo, hi, label], uses: list, segs: list, mini: bool }
	function diagram(lo, hi, opts) {
		opts = opts || {};
		var span = hi - lo;
		function x(f) { return Math.max(0, Math.min(W, (f - lo) / span * W)); }
		var segs = (opts.segs || SEGS).filter(function (s) { return s.hi > lo + EPS && s.lo < hi - EPS; });
		var h = "", y = 0;

		if (opts.mini) {
			h += '<rect class="bg" x="0" y="0" width="' + W + '" height="10"/>';
			segs.forEach(function (s) {
				h += link(segHref(s), '<rect class="sg ' + segKind(s) + '" x="' + x(s.lo).toFixed(1) + '" y="0" width="' + Math.max(1, x(s.hi) - x(s.lo)).toFixed(1) + '" height="10">' + title(showRange(s.lo, s.hi) + " · " + s.modes) + "</rect>");
			});
			if (opts.hl) {
				var a = x(opts.hl[0]), b2 = x(opts.hl[1]);
				h += '<rect class="hl" x="' + (a - 1).toFixed(1) + '" y="-3" width="' + Math.max(3, b2 - a + 2).toFixed(1) + '" height="16"/>';
			}
			var ends = showRange(lo, hi).split("–");
			h += '<text class="ax" x="0" y="24">' + ends[0] + '</text><text class="ax" x="' + W + '" y="24" text-anchor="end">' + ends[1] + "</text>";
			return '<svg class="dia mini" viewBox="-4 -4 ' + (W + 8) + ' 34" role="img" aria-label="Where this sits in the band">' + h + "</svg>";
		}

		// Privilege segments
		if (segs.length) {
			var SB = 30;
			h += '<rect class="bg" x="0" y="0" width="' + W + '" height="' + SB + '" rx="3"/>';
			segs.forEach(function (s) {
				var a = x(s.lo), w = Math.max(1, x(s.hi) - a);
				var label = CLASSES.filter(function (c) { return s.cls.indexOf(c[0]) >= 0; }).map(function (c) { return c[0]; }).join(" ");
				var kind = segKind(s);
				var words = { data: "CW · data", phone: "Phone", all: "All modes", cw: "CW only" }[kind];
				var t = w > (label.length + words.length + 3) * 6.6 + 10 ? label + "   " + words : w > label.length * 7 + 10 ? label : "";
				h += link(segHref(s), '<g><rect class="sg ' + kind + '" x="' + a.toFixed(1) + '" y="0" width="' + w.toFixed(1) + '" height="' + SB + '">' + title(showRange(s.lo, s.hi) + " · " + s.modes) + "</rect>" +
					(a > 0.5 ? '<line class="sgb" x1="' + a.toFixed(1) + '" x2="' + a.toFixed(1) + '" y1="0" y2="' + SB + '"/>' : "") +
					(t ? '<text class="sgt" x="' + (a + 7).toFixed(1) + '" y="19">' + esc(t) + "</text>" : "") + "</g>");
			});
			y = SB + 10;
		}

		var leadTop = segs.length ? 30 : 0;
		// Band plan ranges
		var uses = (opts.uses || USES).filter(function (u) { return u.hi > lo + EPS && u.lo < hi - EPS || (!u.range && u.lo >= lo - EPS && u.lo <= hi + EPS); });
		var ranges = uses.filter(function (u) { return u.range; });
		var spots = uses.filter(function (u) { return !u.range; });
		var lane = lanes(ranges, x), nl = ranges.length ? Math.max.apply(null, lane) + 1 : 0;
		ranges.forEach(function (u, i) {
			var a = x(u.lo), w = Math.max(3, x(u.hi) - a), yy = y + lane[i] * 22;
			var room = Math.floor((w - 10) / 6.1), t = "";
			if (room >= u.name.length) t = u.name;
			else if (room >= 6) t = u.name.slice(0, room - 1).replace(/[\s(·,]+$/, "") + "…";
			h += link(useHref(u), '<g class="k-' + cat(u.mode) + '"><rect class="rg" x="' + a.toFixed(1) + '" y="' + yy + '" width="' + w.toFixed(1) + '" height="18" rx="3">' + title(u.name + " · " + showRange(u.lo, u.hi)) + "</rect>" +
				(t ? '<text class="rgt" x="' + (a + 5).toFixed(1) + '" y="' + (yy + 13) + '">' + esc(t) + "</text>" : "") + "</g>");
		});
		y += nl * 22 + (nl ? 8 : 0);

		// Spots: a tick, and a label where there's room (up to 4 rows)
		if (spots.length) {
			var rows = [[], [], [], [], [], []], top = y;
			spots.sort(function (p, q) { return p.lo - q.lo; });
			var placed = spots.map(function (u) {
				var cx = x(u.lo), label = short(u.lo) + "  " + u.name, w = label.length * 6.3;
				var left = cx + w > W ? cx - w - 4 : cx + 4;
				for (var r = 0; r < rows.length; r++) {
					if (rows[r].every(function (iv) { return left > iv[1] + 6 || left + w < iv[0] - 6; })) {
						rows[r].push([left, left + w]);
						return { u: u, cx: cx, r: r, left: left, label: label };
					}
				}
				return { u: u, cx: cx, r: -1 };
			});
			var used = rows.filter(function (r) { return r.length; }).length;
			var bottom = top + Math.max(1, used) * 17 + 6;
			var labels = "";
			placed.forEach(function (p) {
				var ly = p.r < 0 ? top + 8 : top + p.r * 17 + 12, dy = p.r < 0 ? top + 4 : ly - 4;
				var k = "k-" + cat(p.u.mode);
				h += link(useHref(p.u), '<g class="' + k + '"><line class="sp" x1="' + p.cx.toFixed(1) + '" x2="' + p.cx.toFixed(1) + '" y1="' + leadTop + '" y2="' + dy + '"/>' +
					'<circle class="spd" cx="' + p.cx.toFixed(1) + '" cy="' + dy + '" r="3">' + title(show(p.u.lo) + " · " + p.u.name) + "</circle></g>");
				if (p.r >= 0) labels += link(useHref(p.u), '<text class="spt" x="' + p.left.toFixed(1) + '" y="' + ly + '"><tspan class="fq">' + esc(short(p.u.lo)) + "</tspan>  " + esc(p.u.name) + "</text>");
			});
			h += labels;
			y = bottom;
		}

		// Highlight / mark
		var over = "";
		if (opts.hl) {
			var ha = x(opts.hl[0]), hb = x(opts.hl[1]);
			over += '<rect class="hl" x="' + ha.toFixed(1) + '" y="-4" width="' + Math.max(2, hb - ha).toFixed(1) + '" height="' + (y + 4) + '"/>';
		}
		if (opts.mark) {
			var ma = x(opts.mark[0]), mb = x(opts.mark[1]);
			over += '<rect class="mk" x="' + ma.toFixed(1) + '" y="-4" width="' + Math.max(2, mb - ma).toFixed(1) + '" height="' + (y + 4) + '"/>' +
				'<text class="mkt" x="' + ((ma + mb) / 2).toFixed(1) + '" y="' + (y + 12) + '" text-anchor="middle">' + esc(opts.mark[2] || "") + "</text>";
			y += 14;
		}

		// Axis
		var step = niceStep(span), axis = '<line class="axl" x1="0" x2="' + W + '" y1="' + (y + 2) + '" y2="' + (y + 2) + '"/>';
		var first = Math.ceil((lo - EPS) / step) * step, lastX = -99;
		for (var f = first; f <= hi + EPS; f += step) {
			var tx = x(f);
			axis += '<line class="axl axt" x1="' + tx.toFixed(1) + '" x2="' + tx.toFixed(1) + '" y1="' + (y + 2) + '" y2="' + (y + 6) + '"/>';
			if (tx - lastX > 60 && tx < W - 50) {
				axis += '<text class="ax" x="' + tx.toFixed(1) + '" y="' + (y + 18) + '" text-anchor="' + (tx < 20 ? "start" : "middle") + '">' + tickLabel(f, step) + "</text>";
				lastX = tx;
			}
		}
		axis += '<text class="ax" x="' + W + '" y="' + (y + 18) + '" text-anchor="end">' + unitFor(lo) + "</text>";
		y += 24;

		return '<svg class="dia" viewBox="-4 -6 ' + (W + 8) + " " + (y + 8) + '" role="img" aria-label="Diagram of ' + esc(showRange(lo, hi)) + '">' + over + h + axis + "</svg>";
	}

	// A diagram of [lo, hi] with a strip above showing where it sits in its band.
	function rangeDiagrams(lo, hi, band, opts) {
		opts = opts || {};
		var out = "";
		if (band && band.ham && (lo > band.lo + EPS || hi < band.hi - EPS)) out += diagram(band.lo, band.hi, { mini: true, hl: [lo, hi], segs: band.segs });
		out += diagram(lo, hi, { segs: band && band.ham ? band.segs : [], uses: opts.uses || (band ? band.uses : null), mark: opts.mark, hl: opts.hl });
		if (band && band.ham) out += '<div class="key"><span><i class="sw data"></i>CW and data</span><span><i class="sw phone"></i>Phone and image</span><span><i class="sw all"></i>All modes</span><span><i class="sw cw"></i>CW only</span><span>E A G T: license classes allowed</span></div>';
		var shown = (opts.uses || (band ? band.uses : USES)).filter(function (u) { return u.hi >= lo - EPS && u.lo <= hi + EPS; });
		out += catKey(shown);
		return '<div class="dias">' + out + "</div>";
	}

	// ---------- pages ----------

	var main = document.getElementById("main");

	function crumb(parts) {
		return '<p class="crumb">' + parts.join(" / ") + "</p>";
	}
	function bandCrumb(b) {
		return crumb([link(ROOT, "All"), link(ROOT + b.id, esc(b.name))]);
	}

	function project(k, heading) {
		var m = MODES[k];
		if (!m) return "";
		var h = '<div class="project">';
		h += "<h4>" + esc(heading || m.name) + (m.rx ? '<span class="tag rx">NO LICENSE NEEDED</span>' : "") + "</h4>";
		h += "<p>" + esc(m.what) + "</p>";
		if (m.need && m.need.length) h += "<h3>What you need</h3><ul>" + m.need.map(function (x) { return "<li>" + esc(x) + "</li>"; }).join("") + "</ul>";
		if (m.steps && m.steps.length) h += "<h3>Get it running</h3><ol>" + m.steps.map(function (x) { return "<li>" + esc(x) + "</li>"; }).join("") + "</ol>";
		if (m.links && m.links.length) h += "<h3>Resources</h3><ul>" + m.links.map(function (l) { return "<li>" + ext(l[1], l[0]) + "</li>"; }).join("") + "</ul>";
		h += '<p class="dim">' + link(ROOT + k, "Every " + esc(m.name) + " frequency on this page") + "</p>";
		h += "</div>";
		return h;
	}

	function privTable(f, b) {
		var s = segAt(b, f);
		if (!s) return '<p class="warn">' + show(f) + " is between the segments of " + esc(b.name) + ". Nobody may transmit here.</p>";
		var h = "<table><tr><th>License</th><th>Transmit</th><th>Segment</th></tr>";
		CLASSES.forEach(function (c) {
			var ok = s.cls.indexOf(c[0]) >= 0;
			var modes = ok ? (c[0] === "T" && s.tech ? s.tech : s.modes) : "No";
			h += "<tr><td>" + c[1] + "</td><td" + (ok ? "" : ' class="no"') + ">" + esc(modes) + "</td><td>" + (ok ? link(segHref(s), showRange(s.lo, s.hi)) : "") + "</td></tr>";
		});
		h += "</table>";
		if (s.cls.indexOf("T") >= 0 && b.group === "HF") h += '<p class="dim">Novices have the same HF privileges as Technicians.</p>';
		return h;
	}

	function edgeWarning(f, b) {
		if (f >= 30) return "";
		var sb = signalSide(f);
		var lo = sb === "LSB" ? f - 0.003 : f, hi = sb === "LSB" ? f : f + 0.003;
		var here = segAt(b, f);
		if (!here) return "";
		var bad = [], ok = [];
		CLASSES.forEach(function (c) {
			if (here.cls.indexOf(c[0]) < 0) return;
			var fine = true;
			for (var i = 0; i <= 6; i++) {
				var x = lo + 0.00001 + (hi - lo - 0.00002) * i / 6;
				var s = segAt(b, x);
				if (!s || s.cls.indexOf(c[0]) < 0 || s.modes !== here.modes) { fine = false; break; }
			}
			(fine ? ok : bad).push(c[1]);
		});
		if (!bad.length) return "";
		return '<p class="warn">A 3 kHz ' + sb + " signal with the dial on " + show(f) + " occupies " + showRange(lo, hi) +
			". For " + bad.join(", ") + " licensees that crosses the edge of the " + showRange(here.lo, here.hi) + " segment" +
			(ok.length ? " (" + ok.join(", ") + " licensees are fine)" : "") + ". Move the dial so the whole signal stays inside your privileges.</p>";
	}

	function useRowHtml(u, opts) {
		opts = opts || {};
		return '<tr class="u"><td class="d">' + dot(u) + '</td><td class="f">' + esc(u.range ? compactRange(u.lo, u.hi) + (u.lo < 1 ? " kHz" : u.lo >= 10000 ? " GHz" : " MHz") : show(u.lo)) + "</td><td>" + link(useHref(u), esc(u.name)) +
			(opts.band ? ' <span class="dim">· ' + esc(u.band.name) + "</span>" : "") + '</td><td class="m">' + esc(modeName(u.mode)) + "</td></tr>";
	}
	function useList(list, opts) {
		if (!list.length) return "";
		return '<table class="plan">' + list.map(function (u) { return useRowHtml(u, opts); }).join("") + "</table>";
	}
	function planTable(b) {
		var h = '<table class="plan">';
		b.segs.forEach(function (s) {
			h += '<tr class="seg"><td colspan="4">' + chips(s.cls) + link(segHref(s), showRange(s.lo, s.hi)) + " &nbsp;·&nbsp; " + esc(s.modes) +
				(s.tech && s.cls.indexOf("T") >= 0 ? '<span class="tech">Technician: ' + esc(s.tech) + "</span>" : "") + "</td></tr>";
			if (s.uses.length) h += s.uses.map(function (u) { return useRowHtml(u); }).join("");
			else h += '<tr class="empty"><td></td><td colspan="3">Nothing specific in the band plan.</td></tr>';
		});
		if (b.loose && b.loose.length) h += b.loose.map(function (u) { return useRowHtml(u); }).join("");
		return h + "</table>";
	}
	function catKey(list) {
		var seen = {};
		list.forEach(function (u) { seen[cat(u.mode)] = 1; });
		var items = CAT_NAMES.filter(function (c) { return seen[c[0]]; });
		if (!items.length) return "";
		return '<div class="key">' + items.map(function (c) { return '<span><i class="dot k-' + c[0] + '"></i>' + c[1] + "</span>"; }).join("") + "</div>";
	}

	function pageHome() {
		var tx = [], rx = [];
		Object.keys(MODES).forEach(function (k) {
			if (k === "sdr") return;
			if (!USES.some(function (u) { return u.mode === k; })) return;
			(MODES[k].rx ? rx : tx).push(k);
		});
		function cards(list) {
			return '<div class="cards">' + list.map(function (k) {
				var m = MODES[k];
				var first = m.what.split(/(?<=\.)\s/)[0];
				return link(ROOT + k, '<b><i class="dot k-' + cat(k) + '"></i>' + esc(m.name) + "</b><span>" + esc(first) + "</span>");
			}).join("") + "</div>";
		}
		var h = "<h2>What can I do here?</h2>";
		h += '<p class="sub">Type a frequency, a band or an activity.</p>';
		h += '<p class="lede">Every US amateur band, who may transmit where, what the band plan uses each part for, and popular signals anyone can listen to. Pick anything to see how to get it running: what you need, the steps, and where to learn more.</p>';
		h += '<p class="dim">Try ' + link(ROOT + "14.074", "14.074") + ", " + link(ROOT + "146.520", "146.52") + ", " + link(ROOT + "1090", "1090") + ", " + link(ROOT + "40m", "40m") + " or " + link(ROOT + "aprs", "APRS") + ".</p>";
		h += "<h3>Things to try on the air</h3>" + cards(tx);
		h += "<h3>Things to listen to (no license needed)</h3>" + cards(rx);
		h += project("sdr");
		h += "<h3>Operating considerately</h3><p>Band plans are voluntary agreements, not regulations. Nobody owns a frequency: listen first, ask if it is in use, and expect contests, DXpeditions and emergencies to spill outside the usual segments. Local coordinators can override the national plan, especially for repeaters on VHF and up.</p>";
		h += "<h3>Sources</h3><p>Privileges from " + ext("https://www.ecfr.gov/current/title-47/part-97", "47 CFR Part 97") +
			" (§97.301, §97.305, §97.313), including the 60 m changes of February 13, 2026. Segments from the " + ext("https://www.arrl.org/band-plan", "ARRL band plan") +
			", the " + ext("https://www.arrl.org/files/file/conop.pdf", "Considerate Operator's Frequency Guide") + " (HF), and the ARRL's " + ext("https://www.arrl.org/files/file/8803051.pdf", "detailed packet frequencies") + ". Check both the rules and the plan before you transmit; this page is a guide, not the rules.</p>";
		h += '<p class="dim">' + link("/", "&larr; W2ASM").replace(" data-nav", "") + "</p>";
		return { title: "Frequencies", html: h };
	}

	function pageBand(b) {
		var h = crumb([link(ROOT, "All")]);
		h += "<h2>" + esc(b.name) + "</h2>";
		h += '<p class="sub">' + (b.ham ? showRange(b.lo, b.hi) : "Receive only") + "</p>";
		h += '<p class="lede">' + esc(b.about) + "</p>";
		if (b.ham) {
			h += rangeDiagrams(b.lo, b.hi, b);
			h += "<h3>Band plan by privilege segment</h3>" + planTable(b);
			if (b.rules && b.rules.length) h += "<h3>Rules</h3><ul>" + b.rules.map(function (x) { return "<li>" + esc(x) + "</li>"; }).join("") + "</ul>";
		} else {
			h += "<h3>Frequencies</h3>" + useList(b.uses);
		}
		var modes = [];
		b.uses.forEach(function (u) { if (modes.indexOf(u.mode) < 0) modes.push(u.mode); });
		if (b.ham) h += '<p class="dim">Band plan: ' + ext("https://www.arrl.org/band-plan", "ARRL band plan") + (b.group === "HF" ? " and the " + ext("https://www.arrl.org/files/file/conop.pdf", "Considerate Operator's Frequency Guide") : "") + ". Voluntary; local coordinators may differ.</p>";
		if (modes.length) h += "<h3>Things to try here</h3><p>" + modes.map(function (k) { return link(ROOT + k, esc(modeName(k))); }).join(" · ") + "</p>";
		return { title: b.name, html: h };
	}

	function pageSeg(s) {
		var b = s.band;
		var h = bandCrumb(b);
		h += "<h2>" + showRange(s.lo, s.hi) + "</h2>";
		h += '<p class="sub">' + esc(b.name) + " · " + esc(s.modes) + "</p>";
		h += rangeDiagrams(s.lo, s.hi, b);
		h += "<h3>Who can transmit here</h3>" + privTable((s.lo + s.hi) / 2, b);
		if (b.rules) h += "<h3>Rules for the band</h3><ul>" + b.rules.map(function (x) { return "<li>" + esc(x) + "</li>"; }).join("") + "</ul>";
		h += "<h3>What's here</h3>" + (s.uses.length ? useList(s.uses) : '<p class="dim">Nothing specific in the band plan. Open for any mode the segment allows.</p>');
		return { title: showRange(s.lo, s.hi), html: h };
	}

	function pageUseRange(u) {
		var b = u.band;
		var h = bandCrumb(b);
		h += "<h2>" + esc(u.name) + "</h2>";
		h += '<p class="sub">' + showRange(u.lo, u.hi) + (b.ham ? "" : " · receive") + "</p>";
		h += rangeDiagrams(u.lo, u.hi, b, b.ham ? null : { uses: USES.filter(function (v) { return !v.band.ham; }) });
		if (u.note) h += "<p>" + esc(u.note) + "</p>";
		var inside = b.uses.filter(function (v) { return v !== u && v.lo >= u.lo - EPS && v.hi <= u.hi + EPS; });
		if (inside.length) h += "<h3>Inside this range</h3>" + useList(inside);
		h += project(u.mode);
		if (b.ham) h += "<h3>Who can transmit here</h3>" + privTable(u.lo + (u.hi - u.lo) / 2, b);
		return { title: u.name, html: h };
	}

	function pageMode(k) {
		var m = MODES[k];
		var where = USES.filter(function (u) { return u.mode === k; });
		var h = crumb([link(ROOT, "All")]);
		h += "<h2>" + esc(m.name) + "</h2>";
		h += '<p class="sub">' + (m.rx ? "Receive only · no license needed" : "Amateur radio") + "</p>";
		h += project(k, "Get started").replace(/<p class="dim">[^]*?<\/p><\/div>$/, "</div>");
		if (where.length) h += "<h3>Where to find it</h3>" + useList(where, { band: true });
		return { title: m.name, html: h };
	}

	function pageFreq(f) {
		var spots = USES.filter(function (u) { return !u.range && Math.abs(u.lo - f) < EPS; });
		var b = hamBandAt(f) || hamBandNear(f);
		var h = b ? bandCrumb(b) : (spots[0] ? bandCrumb(spots[0].band) : crumb([link(ROOT, "All")]));
		h += "<h2>" + show(f) + "</h2>";
		var subs = [];
		if (b) subs.push(esc(b.name));
		spots.forEach(function (u) { subs.push(esc(u.name)); });
		h += '<p class="sub">' + (subs.join(" · ") || "Not an amateur band") + "</p>";
		if (b && f < 30) {
			var sbx = signalSide(f), sa = sbx === "LSB" ? f - 0.003 : f, sz = sbx === "LSB" ? f : f + 0.003;
			var wlo = Math.max(b.lo, f - 0.015), whi = Math.min(b.hi, f + 0.015);
			h += rangeDiagrams(wlo, whi, b, { mark: [sa, sz, "3 kHz " + sbx + " signal"] });
		} else if (b) {
			var half = Math.max((b.hi - b.lo) / 40, 0.01);
			h += rangeDiagrams(Math.max(b.lo, f - half), Math.min(b.hi, f + half), b, { mark: [f, f, show(f)] });
		}

		var seen = {};
		spots.forEach(function (u) {
			if (u.note) h += "<p>" + esc(u.note) + "</p>";
			if (!seen[u.mode]) { h += project(u.mode, u.name); seen[u.mode] = 1; }
		});

		var ranges = USES.filter(function (u) { return u.range && f >= u.lo - EPS && f <= u.hi + EPS; });
		if (b && segAt(b, f)) {
			h += "<h3>Who can transmit here</h3>" + privTable(f, b) + edgeWarning(f, b);
		} else if (b) {
			h += "<h3>Who can transmit here</h3>" + privTable(f, b);
		} else {
			var below = BANDS.filter(function (x) { return x.hi < f; }).pop(), above = BANDS.filter(function (x) { return x.lo > f; })[0];
			h += "<h3>Amateur bands nearby</h3><p>No amateur may transmit on " + show(f) + ". ";
			if (below) h += "Below: " + link(ROOT + below.id, esc(below.name)) + " (" + showRange(below.lo, below.hi) + "). ";
			if (above) h += "Above: " + link(ROOT + above.id, esc(above.name)) + " (" + showRange(above.lo, above.hi) + ").";
			h += "</p>";
		}
		if (ranges.length) {
			h += "<h3>Part of</h3>" + useList(ranges, { band: !b });
			ranges.forEach(function (u) { if (!seen[u.mode] && !spots.length) { h += project(u.mode, u.name); seen[u.mode] = 1; } });
		}
		var pool = b ? b.uses : USES.filter(function (u) { return !u.band.ham; });
		var near = pool.filter(function (u) { return !u.range && spots.indexOf(u) < 0; })
			.sort(function (x, y) { return Math.abs(x.lo - f) - Math.abs(y.lo - f); }).slice(0, 6)
			.sort(function (x, y) { return x.lo - y.lo; });
		if (near.length) h += "<h3>Nearby</h3>" + useList(near, { band: !b });
		if (!spots.length && !ranges.length && b && b.ham) {
			h += '<p class="dim">Nothing specific in the band plan at this frequency. ' + (f < 30 ? "Phone is " + sideband(f) + " here. " : "") + "Listen first, then go ahead with any mode your license allows.</p>";
		}
		return { title: show(f), html: h };
	}

	function pageRange(lo, hi) {
		var seg = SEGS.filter(function (s) { return Math.abs(s.lo - lo) < EPS && Math.abs(s.hi - hi) < EPS; })[0];
		if (seg) return pageSeg(seg);
		var u = USES.filter(function (v) { return v.range && Math.abs(v.lo - lo) < EPS && Math.abs(v.hi - hi) < EPS; })[0];
		if (u) return pageUseRange(u);
		var b = hamBandNear(lo) || hamBandNear(hi);
		var h = b ? bandCrumb(b) : crumb([link(ROOT, "All")]);
		h += "<h2>" + showRange(lo, hi) + "</h2>";
		h += rangeDiagrams(lo, hi, b, b ? null : { uses: USES });
		var inside = USES.filter(function (v) { return v.lo >= lo - EPS && v.hi <= hi + EPS; });
		h += "<h3>What's here</h3>" + (inside.length ? useList(inside, { band: true }) : '<p class="dim">Nothing listed in this range.</p>');
		if (b) h += "<h3>Who can transmit at " + show(lo) + "</h3>" + privTable(lo, b);
		return { title: showRange(lo, hi), html: h };
	}

	function pageNone(text) {
		return { title: "Not found", html: crumb([link(ROOT, "All")]) + "<h2>Not found</h2><p>Nothing matches “" + esc(text) + "”. Try a frequency such as 14.074 or 146.52, a band such as 20m, or an activity.</p>" };
	}

	var lastW = 0;
	window.addEventListener("resize", function () {
		clearTimeout(lastW.t);
		lastW = { t: setTimeout(function () { var old = W; fitWidth(); if (W !== old) render(current()); }, 150) };
	});

	function render(r) {
		var p;
		fitWidth();
		switch (r.kind) {
			case "home": p = pageHome(); break;
			case "band": p = pageBand(r.band); break;
			case "mode": p = pageMode(r.mode); break;
			case "range": p = pageRange(r.lo, r.hi); break;
			case "freq": p = pageFreq(r.f); break;
			default: p = pageNone(r.text);
		}
		main.innerHTML = p.html;
		document.title = (r.kind === "home" ? "" : p.title.replace(/&[a-z]+;/g, "") + " — ") + "Frequencies — W2ASM";
		markList(r);
	}

	// ---------- events ----------

	var q = document.getElementById("q");

	function go(r, replace, keepBrowse) {
		var path = pathOf(r);
		if (path !== location.pathname || location.search || location.hash) {
			history[replace ? "replaceState" : "pushState"](null, "", path);
		}
		render(r);
		if (!keepBrowse) document.body.classList.remove("browse");
		if (!replace) window.scrollTo(0, 0);
		main.scrollTop = 0;
	}

	document.addEventListener("click", function (e) {
		var a = e.target.closest && e.target.closest("a[data-nav]");
		if (!a || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button) return;
		var href = a.getAttribute("href");
		if (href.indexOf(ROOT) !== 0) return;
		e.preventDefault();
		if (a.parentNode.parentNode === listEl && a.classList.contains("b") && a.classList.contains("on")) {
			a.parentNode.classList.toggle("open");
			return;
		}
		q.value = "";
		filterList("");
		var browsing = document.body.classList.contains("browse") && a.classList.contains("b");
		go(route(href.slice(ROOT.length)), false, browsing);
	});

	window.addEventListener("popstate", function () { render(current()); });

	function interpret(text) {
		var t = text.trim();
		if (!t) return null;
		var r = route(t.replace(/\s+/g, ""));
		if (r.kind !== "none") return r;
		var lt = t.toLowerCase();
		var mk = Object.keys(MODES).filter(function (k) { return MODES[k].name.toLowerCase() === lt || k === lt; })[0];
		if (mk) return { kind: "mode", mode: mk };
		return null;
	}

	q.addEventListener("input", function () {
		var r = interpret(q.value);
		if (r && (r.kind === "freq" || r.kind === "band" || r.kind === "range")) {
			filterList("");
			go(r, true);
		} else {
			filterList(q.value);
			if (q.value.trim()) document.body.classList.add("browse");
		}
	});
	q.addEventListener("keydown", function (e) {
		if (e.key === "Enter") {
			var r = interpret(q.value);
			if (!r) {
				var first = listEl.querySelector(".kids a.hit") || listEl.querySelector(".band.hit a.b");
				if (first) r = route(first.getAttribute("href").slice(ROOT.length));
			}
			if (r) { filterList(""); go(r); q.blur(); }
		} else if (e.key === "Escape") {
			q.value = "";
			filterList("");
		}
	});

	document.getElementById("browse").addEventListener("click", function () {
		document.body.classList.toggle("browse");
	});

	buildList();
	var start = current();
	if (location.search.length > 1 || location.hash.length > 1) history.replaceState(null, "", pathOf(start));
	render(start);
})();
