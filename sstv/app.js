// SSTV gallery — W2ASM. Reads /sstv/decodes.json (newest first; time, freq_hz, mode and note are optional;
// call is missing until someone reads it, and "" if it can't be read). publish.py adds new ones.
(function () {
	'use strict';

	var BANDS = [
		[1.8, 2.0, '160 m'], [3.5, 4.0, '80 m'], [5.3, 5.41, '60 m'],
		[7.0, 7.3, '40 m'], [10.1, 10.15, '30 m'], [14.0, 14.35, '20 m'],
		[18.068, 18.168, '17 m'], [21.0, 21.45, '15 m'], [24.89, 24.99, '12 m'],
		[28.0, 29.7, '10 m'], [50.0, 54.0, '6 m'], [144.0, 148.0, '2 m'],
		[420.0, 450.0, '70 cm']
	];

	function band(mhz) {
		for (var i = 0; i < BANDS.length; i++)
			if (mhz >= BANDS[i][0] && mhz <= BANDS[i][1]) return BANDS[i][2];
		return '';
	}

	function freqText(hz) {
		if (!hz) return '';
		var mhz = hz / 1e6;
		var s = mhz.toFixed(3) + ' MHz';
		var b = band(mhz);
		return b ? s + ' (' + b + ')' : s;
	}

	function timeText(iso) {
		var d = new Date(iso);
		if (isNaN(d)) return iso || '';
		function p(n) { return (n < 10 ? '0' : '') + n; }
		return d.getUTCFullYear() + '-' + p(d.getUTCMonth() + 1) + '-' + p(d.getUTCDate()) +
			' ' + p(d.getUTCHours()) + ':' + p(d.getUTCMinutes()) + 'Z';
	}

	function el(tag, cls, text) {
		var e = document.createElement(tag);
		if (cls) e.className = cls;
		if (text != null) e.textContent = text;
		return e;
	}

	// The callsign, linked to its QRZ page ("K1ABC/P" looks up K1ABC).
	function callLink(call) {
		var a = el('a', null, call);
		var base = call.split('/').sort(function (x, y) { return y.length - x.length; })[0];
		a.href = 'https://www.qrz.com/db/' + encodeURIComponent(base);
		a.target = '_blank';
		a.rel = 'noopener';
		a.title = call + ' on QRZ';
		return a;
	}

	function caption(d) {
		var parts = [timeText(d.time), freqText(d.freq_hz), d.mode].filter(Boolean);
		return parts.join(' · ');
	}

	var grid = document.getElementById('grid');
	var view = document.getElementById('view');
	var big = document.getElementById('big');
	var cap = document.getElementById('cap');

	function open(d) {
		big.src = '/sstv/img/' + d.file;
		big.alt = d.call ? 'SSTV picture from ' + d.call : 'SSTV picture';
		cap.textContent = '';
		if (d.call) cap.append(callLink(d.call), ' · ');
		cap.append([caption(d), d.note].filter(Boolean).join(' · '));
		if (view.showModal) view.showModal(); else window.open(big.src);
	}
	view.addEventListener('click', function (e) { if (e.target === view || e.target === big) view.close(); });

	fetch('/sstv/decodes.json', { cache: 'no-cache' })
		.then(function (r) { return r.json(); })
		.then(function (list) {
			list.sort(function (a, b) { return (b.time || '').localeCompare(a.time || ''); });
			document.getElementById('count').textContent =
				list.length + (list.length === 1 ? ' picture' : ' pictures') +
				(list.length && list[0].time ? ' · latest ' + timeText(list[0].time) : '');
			list.forEach(function (d) {
				var f = el('figure');
				var b = el('button');
				b.type = 'button';
				var img = el('img');
				img.loading = 'lazy';
				img.decoding = 'async';
				img.src = '/sstv/img/' + d.file;
				img.alt = d.call ? 'SSTV picture from ' + d.call : 'SSTV picture';
				b.appendChild(img);
				b.addEventListener('click', function () { open(d); });
				f.appendChild(b);
				var c = el('figcaption');
				var who = el('div', d.call ? 'call' : 'call unk');
				who.append(d.call ? callLink(d.call) : d.call === '' ? 'Callsign not legible' : 'Callsign not read yet');
				c.appendChild(who);
				c.appendChild(el('div', 'meta', caption(d)));
				if (d.note) c.appendChild(el('div', 'note', d.note));
				f.appendChild(c);
				grid.appendChild(f);
			});
		})
		.catch(function () {
			document.getElementById('count').textContent = 'Could not load the picture list.';
		});
})();
