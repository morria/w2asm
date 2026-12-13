// US amateur bands (ITU Region 2), from 47 CFR Part 97 (97.301, 97.305, 97.313)
// and the ARRL band plan. Frequencies are in MHz.
//
// seg: [lo, hi, classes, modes, technician/novice note]
//   classes: E = Extra, A = Advanced, G = General, T = Technician (and Novice)
// use: [f, name, mode, note]           a single frequency (dial frequency for USB data modes)
//      [lo, hi, name, mode, note]      a range from the band plan

var DATA = "CW, RTTY, data";
var PHONE = "CW, phone, image";
var ALL = "CW, phone, image, RTTY, data";
var TECH_CW = "CW only, 200 W PEP";

var BANDS = [

{ id: "2200m", name: "2200 meters", group: "LF and MF", lo: 0.1357, hi: 0.1378,
  about: "The lowest amateur band, just 2.1 kHz wide. Very slow modes, enormous antennas and a 1 W EIRP limit. Notify the Utilities Technology Council 30 days before you transmit.",
  rules: ["1 W EIRP maximum.", "Notify the Utilities Technology Council at least 30 days before transmitting; no transmitting within 1 km of power-line-carrier lines (97.303(g)).", "Fixed stations only."],
  seg: [[0.1357, 0.1378, "EAG", ALL]],
  use: [[0.1360, 0.1378, "WSPR, FST4W and QRSS", "lf"], [0.1360, "WSPR dial", "wspr", "Signals 1.4–1.6 kHz above dial."]] },

{ id: "630m", name: "630 meters", group: "LF and MF", lo: 0.472, hi: 0.479,
  about: "A 7 kHz-wide band just below the AM broadcast band. Night-time ground and sky wave reaches across the continent with a few watts EIRP. Notify the Utilities Technology Council 30 days before you transmit.",
  rules: ["5 W EIRP maximum (1 W EIRP in parts of Alaska).", "Notify the Utilities Technology Council at least 30 days before transmitting; no transmitting within 1 km of power-line-carrier lines.", "Fixed stations only."],
  seg: [[0.472, 0.479, "EAG", ALL]],
  use: [[0.472, 0.475, "CW and slow modes", "lf"], [0.4742, "WSPR dial", "wspr", "Signals 1.4–1.6 kHz above dial."], [0.4742, "FT8 and FST4 dial", "ft8", "Often used with FST4 and FT8 on the same dial."]] },

{ id: "160m", name: "160 meters", group: "HF", lo: 1.8, hi: 2.0,
  about: "Top Band. A night-time and winter band: ground wave by day, long-distance sky wave after dark. Antennas are big, receiving is hard, and a DXCC on 160 is an achievement. Lower sideband.",
  rules: ["1500 W PEP.", "All modes allowed across the band; the band plan keeps digital and CW at the bottom."],
  seg: [[1.8, 2.0, "EAG", ALL]],
  use: [
	[1.800, 1.810, "Digital modes", "ft8"],
	[1.810, "QRP CW calling", "qrp"],
	[1.8366, "WSPR dial", "wspr"],
	[1.838, "JTTY (preliminary)", "jtty"],
	[1.840, "FT8", "ft8"],
	[1.842, "JS8Call", "js8"],
	[1.843, 2.000, "SSB, SSTV and other wideband modes", "ssb"],
	[1.885, "AM calling", "am"],
	[1.910, "QRP SSB calling", "qrp"],
	[1.995, 2.000, "Experimental", "experimental"],
	[1.999, 2.000, "Beacons", "beacon"]
  ] },

{ id: "80m", name: "80 meters", group: "HF", lo: 3.5, hi: 4.0,
  about: "The night-time regional band: reliable contacts within a few hundred miles after dark, DX in winter. The phone part (3.6–4.0 MHz) is often called 75 meters. Lower sideband.",
  rules: ["1500 W PEP.", "Technicians and Novices: CW only, 3.525–3.600 MHz, 200 W PEP.", "Data is limited to 2.8 kHz bandwidth."],
  seg: [
	[3.500, 3.525, "E", DATA],
	[3.525, 3.600, "EAGT", DATA, TECH_CW],
	[3.600, 3.700, "E", PHONE],
	[3.700, 3.800, "EA", PHONE],
	[3.800, 4.000, "EAG", PHONE]
  ],
  use: [
	[3.500, 3.510, "CW DX window", "dx"],
	[3.560, "QRP CW calling", "qrp"],
	[3.5686, "WSPR dial", "wspr"],
	[3.570, 3.600, "RTTY and data", "rtty"],
	[3.573, "FT8", "ft8"],
	[3.575, "JTTY (preliminary)", "jtty"],
	[3.575, "FT4", "ft4"],
	[3.578, "JS8Call", "js8"],
	[3.580, "PSK31", "psk"],
	[3.585, 3.600, "Automatic data stations (Winlink)", "winlink", "FCC-designated segment for automatically controlled digital stations (97.221)."],
	[3.590, "RTTY and data DX", "rtty"],
	[3.790, 3.800, "SSB DX window", "dx"],
	[3.845, "SSTV", "sstv"],
	[3.885, "AM calling", "am"],
	[3.985, "QRP SSB calling", "qrp"]
  ] },

{ id: "60m", name: "60 meters", group: "HF", lo: 5.3305, hi: 5.4065,
  about: "A small, shared band between 80 and 40 meters: great for regional contacts in the daytime and NVIS. Since February 13, 2026, US amateurs have a 15 kHz band (5351.5–5366.5 kHz) at 9.15 W ERP plus four 100 W ERP channels. Upper sideband, and every signal must fit in 2.8 kHz.",
  rules: [
	"Secondary to government stations: you must not interfere with them and must accept interference.",
	"5351.5–5366.5 kHz: 9.15 W ERP maximum, 2.8 kHz bandwidth.",
	"Channels centered on 5332, 5348, 5373 and 5405 kHz: 100 W ERP maximum, 2.8 kHz bandwidth. Tune USB 1.5 kHz below the center (5330.5, 5346.5, 5371.5, 5403.5).",
	"ERP is relative to a half-wave dipole; keep gain data in your records if you use anything else.",
	"Phone, CW and data all use USB. Put CW and data 1.5 kHz above the USB dial frequency, which is the channel center.",
	"In the 15 kHz band, the ARRL plan asks multiple QRP users to share with one signal per channel."
  ],
  seg: [
	[5.3305, 5.3335, "EAG", "USB phone, CW, data (100 W ERP)"],
	[5.3465, 5.3495, "EAG", "USB phone, CW, data (100 W ERP)"],
	[5.3515, 5.3665, "EAG", "USB phone, CW, data (9.15 W ERP)"],
	[5.3715, 5.3745, "EAG", "USB phone, CW, data (100 W ERP)"],
	[5.4035, 5.4065, "EAG", "USB phone, CW, data (100 W ERP)"]
  ],
  use: [
	[5.3305, "Channel 1 (USB dial, center 5332)", "ssb", "For CW or data, center your signal on 5332 kHz: with the dial here, that is a 1500 Hz audio tone."],
	[5.3465, "Channel 2 (USB dial, center 5348)", "ssb"],
	[5.357, "FT8", "ft8"],
	[5.3647, "WSPR dial (US)", "wspr"],
	[5.3715, "Channel 4 (USB dial, center 5373)", "ssb"],
	[5.4035, "Channel 5 (USB dial, center 5405)", "ssb"]
  ] },

{ id: "40m", name: "40 meters", group: "HF", lo: 7.0, hi: 7.3,
  about: "The workhorse band: regional by day, worldwide at night, open almost any hour. Lower sideband. Broadcast stations share the band outside the Americas.",
  rules: ["1500 W PEP.", "Technicians and Novices: CW only, 7.025–7.125 MHz, 200 W PEP.", "Data is limited to 2.8 kHz bandwidth."],
  seg: [
	[7.000, 7.025, "E", DATA],
	[7.025, 7.125, "EAGT", DATA, TECH_CW],
	[7.125, 7.175, "EA", PHONE],
	[7.175, 7.300, "EAG", PHONE]
  ],
  use: [
	[7.030, "QRP CW calling", "qrp"],
	[7.0386, "WSPR dial", "wspr"],
	[7.040, "RTTY and data DX", "rtty"],
	[7.0475, "FT4", "ft4"],
	[7.070, "PSK31", "psk"],
	[7.074, "FT8", "ft8"],
	[7.078, "JS8Call", "js8"],
	[7.090, "JTTY (preliminary)", "jtty"],
	[7.080, 7.125, "RTTY and data", "rtty"],
	[7.100, 7.105, "Automatic data stations (Winlink)", "winlink", "FCC-designated segment for automatically controlled digital stations (97.221)."],
	[7.171, "SSTV", "sstv"],
	[7.173, "Digital SSTV", "dsstv"],
	[7.285, "QRP SSB calling", "qrp"],
	[7.290, "AM calling", "am"]
  ] },

{ id: "30m", name: "30 meters", group: "HF", lo: 10.1, hi: 10.15,
  about: "A narrow CW and digital band between 40 and 20 meters. No phone, no contests, and good propagation day and night. 200 W PEP maximum.",
  rules: ["200 W PEP maximum.", "No phone or image. CW, RTTY and data only.", "Secondary to fixed stations outside the US."],
  seg: [[10.100, 10.150, "EAG", DATA]],
  use: [
	[10.106, "QRP CW calling", "qrp"],
	[10.130, "JS8Call", "js8"],
	[10.130, 10.140, "RTTY and data", "rtty"],
	[10.136, "FT8", "ft8"],
	[10.1387, "WSPR dial", "wspr"],
	[10.140, "JTTY (preliminary)", "jtty"],
	[10.140, "FT4", "ft4"],
	[10.142, "PSK31", "psk"],
	[10.140, 10.150, "Automatic data stations (Winlink)", "winlink", "FCC-designated segment for automatically controlled digital stations (97.221)."]
  ] },

{ id: "20m", name: "20 meters", group: "HF", lo: 14.0, hi: 14.35,
  about: "The classic DX band: open somewhere in the world most of the day, around the clock near solar maximum. Upper sideband.",
  rules: ["1500 W PEP.", "Data is limited to 2.8 kHz bandwidth."],
  seg: [
	[14.000, 14.025, "E", DATA],
	[14.025, 14.150, "EAG", DATA],
	[14.150, 14.175, "E", PHONE],
	[14.175, 14.225, "EA", PHONE],
	[14.225, 14.350, "EAG", PHONE]
  ],
  use: [
	[14.000, 14.025, "CW DX", "dx"],
	[14.060, "QRP CW calling", "qrp"],
	[14.070, "PSK31", "psk"],
	[14.070, 14.095, "RTTY and data", "rtty"],
	[14.074, "FT8", "ft8"],
	[14.078, "JS8Call", "js8"],
	[14.080, "FT4", "ft4"],
	[14.095, 14.0995, "Automatic data stations (Winlink)", "winlink", "FCC-designated segment for automatically controlled digital stations (97.221)."],
	[14.090, "JTTY (preliminary)", "jtty", "The main JTTY meeting place."],
	[14.0956, "WSPR dial", "wspr"],
	[14.100, "NCDXF/IARU beacons", "ncdxf", "Keep this frequency clear: ±500 Hz."],
	[14.1005, 14.112, "Automatic data stations (Winlink)", "winlink", "FCC-designated segment for automatically controlled digital stations (97.221)."],
	[14.230, "SSTV", "sstv"],
	[14.233, "Digital SSTV", "dsstv"],
	[14.236, "FreeDV digital voice", "freedv"],
	[14.285, "QRP SSB calling", "qrp"],
	[14.286, "AM calling", "am"],
	[14.300, "Maritime Mobile Service Net", "nets", "Kept clear for maritime and emergency traffic."]
  ] },

{ id: "17m", name: "17 meters", group: "HF", lo: 18.068, hi: 18.168,
  about: "A WARC band: no contests, so it's a relaxed place for DX when 20 meters is crowded. Upper sideband.",
  rules: ["1500 W PEP.", "Data is limited to 2.8 kHz bandwidth."],
  seg: [
	[18.068, 18.110, "EAG", DATA],
	[18.110, 18.168, "EAG", PHONE]
  ],
  use: [
	[18.096, "QRP CW calling", "qrp"],
	[18.100, "FT8", "ft8"],
	[18.100, 18.105, "RTTY and data", "rtty"],
	[18.100, "JTTY (preliminary)", "jtty"],
	[18.104, "FT4", "ft4"],
	[18.104, "JS8Call", "js8"],
	[18.1046, "WSPR dial", "wspr"],
	[18.105, 18.110, "Automatic data stations (Winlink)", "winlink", "FCC-designated segment for automatically controlled digital stations (97.221)."],
	[18.110, "NCDXF/IARU beacons", "ncdxf", "Keep this frequency clear: ±500 Hz."],
	[18.130, "QRP SSB calling", "qrp"],
	[18.1625, "Digital voice", "freedv"]
  ] },

{ id: "15m", name: "15 meters", group: "HF", lo: 21.0, hi: 21.45,
  about: "A daytime DX band that comes alive near solar maximum. Upper sideband. Technicians have CW privileges here.",
  rules: ["1500 W PEP.", "Technicians and Novices: CW only, 21.025–21.200 MHz, 200 W PEP.", "Data is limited to 2.8 kHz bandwidth."],
  seg: [
	[21.000, 21.025, "E", DATA],
	[21.025, 21.200, "EAGT", DATA, TECH_CW],
	[21.200, 21.225, "E", PHONE],
	[21.225, 21.275, "EA", PHONE],
	[21.275, 21.450, "EAG", PHONE]
  ],
  use: [
	[21.060, "QRP CW calling", "qrp"],
	[21.070, "PSK31", "psk"],
	[21.070, 21.110, "RTTY and data", "rtty"],
	[21.074, "FT8", "ft8"],
	[21.078, "JS8Call", "js8"],
	[21.090, 21.100, "Automatic data stations (Winlink)", "winlink", "FCC-designated segment for automatically controlled digital stations (97.221)."],
	[21.090, "JTTY (preliminary)", "jtty", "Sits at the bottom edge of the 21.090–21.100 MHz automatic data segment; keep signals clear of Winlink gateways."],
	[21.0946, "WSPR dial", "wspr"],
	[21.140, "FT4", "ft4"],
	[21.150, "NCDXF/IARU beacons", "ncdxf", "Keep this frequency clear: ±500 Hz."],
	[21.340, "SSTV", "sstv"],
	[21.385, "QRP SSB calling", "qrp"]
  ] },

{ id: "12m", name: "12 meters", group: "HF", lo: 24.89, hi: 24.99,
  about: "A WARC band between 15 and 10 meters with no contests. Daytime DX in good solar years, sporadic-E in summer. Upper sideband.",
  rules: ["1500 W PEP.", "Data is limited to 2.8 kHz bandwidth."],
  seg: [
	[24.890, 24.930, "EAG", DATA],
	[24.930, 24.990, "EAG", PHONE]
  ],
  use: [
	[24.906, "QRP CW calling", "qrp"],
	[24.915, "FT8", "ft8"],
	[24.919, "FT4", "ft4"],
	[24.920, 24.925, "RTTY and data", "rtty"],
	[24.920, "JTTY (preliminary)", "jtty"],
	[24.922, "JS8Call", "js8"],
	[24.9246, "WSPR dial", "wspr"],
	[24.925, 24.930, "Automatic data stations (Winlink)", "winlink", "FCC-designated segment for automatically controlled digital stations (97.221)."],
	[24.930, "NCDXF/IARU beacons", "ncdxf", "Keep this frequency clear: ±500 Hz."],
	[24.950, "QRP SSB calling", "qrp"]
  ] },

{ id: "10m", name: "10 meters", group: "HF", lo: 28.0, hi: 29.7,
  about: "A huge band that swings from dead to wide open with the solar cycle, plus sporadic-E in summer. Technicians can use CW, data and SSB voice up to 28.5 MHz. Upper sideband, with FM and repeaters at the top.",
  rules: ["1500 W PEP.", "Technicians and Novices: CW, RTTY and data 28.0–28.3 MHz; CW and SSB phone 28.3–28.5 MHz; 200 W PEP.", "Data is limited to 2.8 kHz bandwidth below 28.3 MHz.", "FM phone is allowed only above 29.0 MHz."],
  seg: [
	[28.000, 28.300, "EAGT", DATA, "CW, RTTY, data, 200 W PEP"],
	[28.300, 28.500, "EAGT", PHONE, "CW and SSB phone only, 200 W PEP"],
	[28.500, 29.700, "EAG", PHONE]
  ],
  use: [
	[28.000, 28.070, "CW", "cw"],
	[28.060, "QRP CW calling", "qrp"],
	[28.070, 28.120, "RTTY and data", "rtty"],
	[28.074, "FT8", "ft8"],
	[28.078, "JS8Call", "js8"],
	[28.120, "PSK31", "psk"],
	[28.120, 28.189, "Automatic data stations (Winlink)", "winlink", "FCC-designated segment for automatically controlled digital stations (97.221)."],
	[28.090, "JTTY (preliminary)", "jtty"],
	[28.1246, "WSPR dial", "wspr"],
	[28.180, "FT4", "ft4"],
	[28.150, 28.190, "CW", "cw"],
	[28.190, 28.225, "Beacons", "beacon"],
	[28.200, 28.300, "Beacons (ARRL band plan)", "beacon", "The ARRL band plan puts beacons at 28.200–28.300; the Considerate Operator's Frequency Guide uses 28.190–28.225."],
	[28.200, "NCDXF/IARU beacons", "ncdxf", "Keep this frequency clear: ±500 Hz."],
	[28.385, "QRP SSB calling", "qrp"],
	[28.400, "SSB calling", "ssb", "The usual place to start an SSB contact on 10 meters, and a popular spot for Technicians."],
	[28.680, "SSTV", "sstv"],
	[29.000, 29.200, "AM", "am"],
	[29.300, 29.510, "Satellite downlinks", "sat"],
	[29.520, 29.580, "FM repeater inputs", "repeater"],
	[29.600, "FM simplex calling", "fm"],
	[29.620, 29.680, "FM repeater outputs", "repeater"]
  ] },

{ id: "6m", name: "6 meters", group: "VHF and UHF", lo: 50, hi: 54,
  about: "The Magic Band: usually quiet, then suddenly open across the continent on sporadic-E, mostly in summer. Technicians have full privileges here.",
  rules: ["1500 W PEP.", "50.0–50.1 MHz is CW only.", "All license classes have full privileges."],
  seg: [
	[50.0, 50.1, "EAGT", "CW only"],
	[50.1, 54.0, "EAGT", ALL]
  ],
  use: [

	[50.000, 50.100, "CW and beacons", "cw"],
	[50.060, 50.080, "Beacon subband", "beacon"],
	[50.090, "CW calling", "cw"],
	[50.100, 50.300, "SSB and CW", "weak"],
	[50.100, 50.125, "DX window", "dx"],
	[50.125, "SSB calling", "weak"],
	[50.160, "JTTY (preliminary)", "jtty", "This suggestion falls in the part of 6 m the band plan uses for SSB and CW, and it may move."],
	[50.260, "MSK144 meteor scatter", "msk144"],
	[50.275, "Q65", "q65"],
	[50.293, "WSPR dial", "wspr"],
	[50.300, 50.600, "All modes", "experimental"],
	[50.313, "FT8", "ft8"],
	[50.318, "FT4", "ft4"],
	[50.400, "AM calling", "am"],
	[50.600, 50.800, "Nonvoice communications", "packet"],
	[50.620, "Digital (packet) calling", "packet"],
	[50.800, 51.000, "Radio remote control (20 kHz channels)", "rc"],
	[51.000, 51.100, "Pacific DX window", "dx"],
	[51.120, 51.480, "Repeater inputs (19 channels)", "repeater"],
	[51.120, 51.180, "Digital repeater inputs", "dv"],
	[51.500, 51.600, "Simplex (6 channels)", "fm"],
	[51.620, 51.980, "Repeater outputs (19 channels)", "repeater"],
	[51.620, 51.680, "Digital repeater outputs", "dv"],
	[52.000, 52.480, "Repeater inputs (23 channels)", "repeater"],
	[52.020, "FM simplex", "fm"],
	[52.040, "FM simplex", "fm"],
	[52.200, "Test pair input", "repeater"],
	[52.500, 52.980, "Repeater outputs (23 channels)", "repeater"],
	[52.525, "Primary FM simplex", "fm"],
	[52.540, "Secondary FM simplex", "fm"],
	[52.700, "Test pair output", "repeater"],
	[53.000, 53.480, "Repeater inputs (19 channels)", "repeater"],
	[53.000, "Remote base FM simplex", "fm"],
	[53.020, "FM simplex", "fm"],
	[53.100, 53.400, "Radio remote control", "rc"],
	[53.500, 53.980, "Repeater outputs (19 channels)", "repeater"],
	[53.500, 53.800, "Radio remote control", "rc"],
	[53.520, "FM simplex", "fm"],
	[53.900, "FM simplex", "fm"]
  ] },

{ id: "2m", name: "2 meters", group: "VHF and UHF", lo: 144, hi: 148,
  about: "The most-used band in the US: FM repeaters and simplex, APRS, packet, satellites and the ISS, plus weak-signal CW and SSB at the bottom. Local repeater coordinators adapt this plan.",
  rules: ["1500 W PEP.", "144.0–144.1 MHz is CW only.", "All license classes have full privileges."],
  seg: [
	[144.0, 144.1, "EAGT", "CW only"],
	[144.1, 148.0, "EAGT", ALL]
  ],
  use: [

	[144.000, 144.050, "EME (moonbounce) CW", "eme"],
	[144.050, 144.100, "General CW and weak signals", "cw"],
	[144.100, 144.200, "EME and weak-signal SSB", "weak"],
	[144.150, "MSK144 meteor scatter", "msk144"],
	[144.160, "JTTY (preliminary)", "jtty"],
	[144.170, "FT4", "ft4"],
	[144.174, "FT8", "ft8"],
	[144.200, "National SSB calling", "weak"],
	[144.200, 144.275, "General SSB", "weak"],
	[144.275, 144.300, "Propagation beacons", "beacon"],
	[144.300, 144.500, "New OSCAR subband (satellites)", "sat"],
	[144.390, "APRS", "aprs"],
	[144.489, "WSPR dial", "wspr"],
	[144.490, "ISS voice uplink (Americas)", "iss"],
	[144.500, 144.600, "Linear translator inputs", "sat"],
	[144.600, 144.900, "FM repeater inputs", "repeater"],
	[144.900, 145.100, "Weak signal and FM simplex", "fm"],
	[145.010, 145.090, "Packet (odd hundredths: 145.01, .03, .05, .07, .09)", "packet", "The band plan notes these are widely used for packet."],
	[145.100, 145.200, "Linear translator outputs", "sat"],
	[145.200, 145.500, "FM repeater outputs", "repeater"],
	[145.500, 145.800, "Miscellaneous and experimental", "experimental"],
	[145.800, 146.000, "OSCAR subband (satellites)", "sat"],
	[145.800, "ISS voice and SSTV downlink", "iss"],
	[145.825, "ISS APRS digipeater", "aprs"],
	[145.990, "ISS cross-band repeater uplink (PL 67)", "iss"],
	[146.010, 146.370, "FM repeater inputs", "repeater"],
	[146.400, 146.580, "FM simplex", "fm", "146.40 is a repeater input in some areas."],
	[146.520, "National FM simplex calling", "fm"],
	[146.610, 146.970, "FM repeater outputs", "repeater"],
	[147.000, 147.390, "FM repeater outputs", "repeater"],
	[147.420, 147.570, "FM simplex", "fm"],
	[147.600, 147.990, "FM repeater inputs", "repeater"]
  ] },

{ id: "1.25m", name: "1.25 meters", group: "VHF and UHF", lo: 219, hi: 225,
  about: "The 222 MHz band: quieter repeaters and a loyal weak-signal crowd. Novices have privileges here too.",
  rules: ["219–220 MHz: point-to-point digital message forwarding only, 50 W PEP, notify ARRL 30 days ahead.", "222–225 MHz: 1500 W PEP; Novices limited to 25 W PEP."],
  seg: [
	[219.0, 220.0, "EAGT", "Fixed digital message forwarding only"],
	[222.0, 225.0, "EAGT", ALL]
  ],
  use: [

	[222.000, 222.150, "Weak-signal CW and SSB", "weak"],
	[222.000, 222.025, "EME (moonbounce)", "eme"],
	[222.050, 222.060, "Propagation beacons", "beacon"],
	[222.100, "SSB and CW calling", "weak"],
	[222.150, 222.250, "Local coordinator's option", "experimental"],
	[222.250, 223.380, "FM repeater inputs", "repeater"],
	[223.400, 223.520, "FM simplex", "fm"],
	[223.500, "National FM simplex calling", "fm"],
	[223.520, 223.640, "Digital and packet", "packet"],
	[223.640, 223.700, "Links and control", "experimental"],
	[223.850, 224.980, "FM repeater outputs", "repeater"]
  ] },

{ id: "70cm", name: "70 centimeters", group: "VHF and UHF", lo: 420, hi: 450,
  about: "A wide band shared with government radar: FM and digital voice repeaters, satellites, amateur TV and weak-signal work. Technicians have full privileges.",
  rules: ["1500 W PEP, with limits near some military radar sites (97.313).", "420–430 MHz is not available north of Line A (near the Canadian border).", "All license classes have full privileges."],
  seg: [[420, 450, "EAGT", ALL]],
  use: [

	[420.000, 426.000, "ATV repeater or simplex", "atv"],
	[421.250, "ATV video control", "atv"],
	[426.000, 432.000, "ATV simplex", "atv"],
	[427.250, "ATV simplex video carrier", "atv"],
	[432.000, 432.070, "EME (moonbounce)", "eme"],
	[432.070, 432.100, "Weak-signal CW", "cw"],
	[432.100, "70 cm calling", "weak"],
	[432.100, 432.300, "Mixed-mode and weak signal", "weak"],
	[432.300, 432.400, "Propagation beacons", "beacon"],
	[432.400, 433.000, "Mixed-mode and weak signal", "weak"],
	[433.000, 435.000, "Auxiliary and repeater links", "experimental"],
	[433.920, "ISM gadgets (receive)", "ism", "License-free devices share this frequency: weather stations, sensors, key fobs."],
	[435.000, 438.000, "Satellites only", "sat"],
	[437.800, "ISS cross-band repeater downlink", "iss"],
	[438.000, 444.000, "ATV repeater input and repeater links", "atv"],
	[439.250, "ATV video carrier", "atv"],
	[440.000, 450.000, "Digital voice repeaters (DMR, D-STAR, Fusion)", "dv", "Not a separate band plan segment: digital repeaters share the FM repeater pairs. Your local coordinator's list shows which are which."],
	[442.000, 445.000, "Repeater inputs and outputs (local option)", "repeater"],
	[445.000, 447.000, "Shared: links, repeaters and simplex (local option)", "fm"],
	[446.000, "National FM simplex calling", "fm"],
	[447.000, 450.000, "Repeater inputs and outputs (local option)", "repeater"]
  ] },

{ id: "33cm", name: "33 centimeters", group: "VHF and UHF", lo: 902, hi: 928,
  about: "The 900 MHz band, shared with ISM devices, LoRa and Meshtastic. Repeaters, weak signal, and fast data links.",
  rules: ["1500 W PEP.", "Amateurs are secondary to industrial and government users and must accept interference from ISM devices.", "Restricted in parts of Colorado and Wyoming."],
  seg: [[902, 928, "EAGT", ALL]],
  use: [

	[902.000, 903.400, "Weak signal and calling", "weak", "902.000–902.075 may be repeater inputs or weak signal, depending on the region."],
	[902.100, "Weak-signal calling (regional)", "weak"],
	[903.100, "Weak-signal calling (regional)", "weak"],
	[903.400, 909.000, "Mixed modes", "experimental"],
	[906.875, "Meshtastic US LongFast", "meshtastic", "Default for most US Meshtastic nodes, which usually run license-free under Part 15."],
	[909.000, 927.000, "Broadband analog and digital (repeaters paired 25 MHz apart)", "repeater", "Regional coordinators often adjust the 33 cm plan; locally coordinated plans take precedence."],
	[927.075, 927.125, "FM simplex", "fm"],
	[927.500, "FM simplex calling", "fm"]
  ] },

{ id: "23cm", name: "23 centimeters", group: "Microwave", lo: 1240, hi: 1300,
  about: "The lowest microwave band, and the one with the most activity: repeaters, weak signal, EME, satellites and ATV. Novices may use 1270–1295 MHz at 5 W PEP.",
  rules: ["1500 W PEP.", "Secondary to radiolocation (radar) and GPS/Galileo; must not interfere with them."],
  seg: [[1240, 1300, "EAGT", ALL]],
  use: [

	[1240.000, 1246.000, "ATV channel 1", "atv"],
	[1246.000, 1248.000, "Point-to-point links", "experimental"],
	[1252.000, 1258.000, "ATV channel 2", "atv"],
	[1258.000, 1260.000, "Point-to-point links", "experimental"],
	[1260.000, 1270.000, "Satellite uplinks", "sat"],
	[1270.000, 1276.000, "Repeater inputs", "repeater"],
	[1276.000, 1282.000, "ATV channel 3", "atv"],
	[1282.000, 1288.000, "Repeater outputs", "repeater"],
	[1294.500, "National FM simplex calling", "fm"],
	[1295.000, 1297.000, "Narrowband segment", "microwave"],
	[1295.800, 1296.080, "EME (moonbounce)", "eme"],
	[1296.080, 1296.200, "Weak-signal CW and SSB", "microwave"],
	[1296.100, "CW and SSB calling", "microwave"],
	[1296.200, 1296.400, "Propagation beacons", "beacon"],
	[1297.000, 1300.000, "Digital", "experimental"]
  ] },

{ id: "13cm", name: "13 centimeters", group: "Microwave", lo: 2300, hi: 2450,
  about: "Two pieces: 2300–2310 MHz for weak signal and 2390–2450 MHz, which overlaps Wi-Fi channels 1–6. AREDN mesh nodes use the part just below Wi-Fi channel 1 at higher power than Wi-Fi allows.",
  rules: ["1500 W PEP.", "Amateur segments are 2300–2310 and 2390–2450 MHz.", "No encryption: mesh networks must run in the clear under Part 97."],
  seg: [[2300, 2310, "EAGT", ALL], [2390, 2450, "EAGT", ALL]],
  use: [

	[2304.000, 2304.300, "Weak signal and EME", "microwave"],
	[2304.100, "National weak-signal calling", "microwave"],
	[2304.300, 2304.400, "Propagation beacons", "beacon"],
	[2305.000, 2310.000, "Shared with wireless services", "experimental"],
	[2390.000, 2450.000, "AREDN mesh networking", "mesh"],
	[2400.000, 2410.000, "Amateur satellites", "sat"],
	[2410.000, 2450.000, "Broadband modes", "experimental"]
  ] },

{ id: "5cm", name: "5 centimeters", group: "Microwave", lo: 5650, hi: 5925,
  about: "Overlaps 5 GHz Wi-Fi. The main band for AREDN mesh backbone links; also weak signal at 5760 MHz and satellite links.",
  rules: ["1500 W PEP.", "Secondary allocation; share with radar and ISM."],
  seg: [[5650, 5925, "EAGT", ALL]],
  use: [

	[5650.000, 5670.000, "Satellite uplinks", "sat"],
	[5650.000, 5925.000, "AREDN mesh networking", "mesh"],
	[5675.000, 5750.000, "Broadband analog and digital", "experimental"],
	[5759.000, 5761.000, "Weak signal", "microwave"],
	[5760.000, 5760.100, "EME (moonbounce)", "eme"],
	[5760.100, "National weak-signal calling", "microwave"],
	[5760.300, 5760.400, "Propagation beacons", "beacon"],
	[5850.000, 5925.000, "Broadband analog and digital", "experimental"]
  ] },

{ id: "3cm", name: "3 centimeters", group: "Microwave", lo: 10000, hi: 10500,
  about: "The most active microwave band for rovers and contests. Narrowband stations meet at 10368.1 MHz; the top of the band is shared with satellites.",
  rules: ["1500 W PEP.", "Secondary to radiolocation."],
  seg: [[10000, 10500, "EAGT", ALL]],
  use: [

	[10125.000, 10200.000, "Broadband (paired)", "experimental"],
	[10200.000, 10300.000, "Wideband (Gunnplexers)", "experimental"],
	[10367.000, 10370.000, "Weak signal and narrowband FM", "microwave"],
	[10368.100, "National weak-signal calling", "microwave"],
	[10368.300, 10368.400, "Propagation beacons", "beacon"],
	[10375.000, 10450.000, "Broadband (paired)", "experimental"],
	[10450.000, 10500.000, "Satellites (space and telecommand)", "sat"]
  ] },

{ id: "1.2cm", name: "1.2 centimeters", group: "Microwave", lo: 24000, hi: 24250,
  about: "The 24 GHz band. Water vapor absorption limits range in humid weather, but dry winter days can carry 100+ miles.",
  rules: ["1500 W PEP.", "24.00–24.05 GHz is primary amateur; the rest is secondary."],
  seg: [[24000, 24250, "EAGT", ALL]],
  use: [[24192.100, "Weak-signal calling", "microwave"]] },

{ id: "6mm", name: "6 millimeters", group: "Microwave", lo: 47000, hi: 47200,
  about: "The 47 GHz band: rover and experimenter territory.",
  rules: ["1500 W PEP."],
  seg: [[47000, 47200, "EAGT", ALL]],
  use: [[47088.100, "Weak-signal calling", "microwave"]] },

{ id: "4mm", name: "4 millimeters", group: "Microwave", lo: 76000, hi: 81000,
  about: "76–81 GHz, shared with automotive radar. Experimental gear and short-range links.",
  rules: ["1500 W PEP."],
  seg: [[76000, 81000, "EAGT", ALL]],
  use: [[76000, 81000, "Experimental", "experimental"]] },

{ id: "2.5mm", name: "2.5 millimeters", group: "Microwave", lo: 122250, hi: 123000,
  about: "122.25–123 GHz. Experimental.",
  rules: ["Secondary allocation."],
  seg: [[122250, 123000, "EAGT", ALL]],
  use: [] },

{ id: "2mm", name: "2 millimeters", group: "Microwave", lo: 134000, hi: 141000,
  about: "134–141 GHz. Experimental.",
  rules: ["1500 W PEP."],
  seg: [[134000, 141000, "EAGT", ALL]],
  use: [] },

{ id: "1mm", name: "1 millimeter", group: "Microwave", lo: 241000, hi: 250000,
  about: "241–250 GHz. Experimental.",
  rules: ["1500 W PEP."],
  seg: [[241000, 250000, "EAGT", ALL]],
  use: [] }
];

// Receive-only: popular things to listen to outside (and inside) the amateur bands.
// Grouped like bands so the list and URLs work the same way.
var LISTEN = [

{ id: "time-signals", name: "Time stations", lo: 2.5, hi: 25,
  about: "Time signal stations broadcast continuously and make perfect propagation indicators.",
  use: [
	[2.500, "WWV / WWVH", "time"], [3.330, "CHU (Canada)", "time"], [5.000, "WWV / WWVH", "time"],
	[7.850, "CHU (Canada)", "time"], [10.000, "WWV / WWVH", "time"], [14.670, "CHU (Canada)", "time"],
	[15.000, "WWV / WWVH", "time"], [20.000, "WWV", "time"], [25.000, "WWV", "time"]
  ] },

{ id: "aviation", name: "Aviation", lo: 8.977, hi: 1090,
  about: "Aircraft transmit positions, messages and voice. All of it is easy to receive with an SDR.",
  use: [
	[8.977, "HFDL (one of many)", "hfdl", "HFDL ground stations use dozens of frequencies from 2.9 to 22 MHz; dumphfdl's documentation has the current table. 8977, 10081, 11384, 13276 and 17919 kHz are good starting points."],
	[118.000, 137.000, "Airband voice (AM)", "air"],
	[129.125, "ACARS", "acars"], [130.025, "ACARS", "acars"], [130.450, "ACARS", "acars"],
	[131.125, "ACARS", "acars"], [131.550, "ACARS (primary US)", "acars"],
	[136.650, "VDL Mode 2", "acars"], [136.700, "VDL Mode 2", "acars"], [136.800, "VDL Mode 2", "acars"],
	[136.975, "VDL Mode 2 (common worldwide)", "acars"],
	[978.000, "UAT (US general aviation)", "uat"],
	[1090.000, "ADS-B / Mode S", "adsb"]
  ] },

{ id: "ships", name: "Ships and marine", lo: 4.235, hi: 162.025,
  about: "Ships, the Coast Guard and marine weather.",
  use: [
	[4.235, "Coast Guard weather fax (NMF Boston)", "wxfax"], [6.3405, "Coast Guard weather fax (NMF Boston)", "wxfax"],
	[9.110, "Coast Guard weather fax (NMF Boston)", "wxfax"], [12.750, "Coast Guard weather fax (NMF Boston)", "wxfax"],
	[156.000, 162.025, "Marine VHF", "marine"],
	[156.800, "Marine channel 16 (distress and calling)", "marine"],
	[161.975, "AIS channel 1 (87B)", "ais"], [162.025, "AIS channel 2 (88B)", "ais"]
  ] },

{ id: "weather", name: "Weather", lo: 137, hi: 1694.1,
  about: "Weather radio, satellites and balloons.",
  use: [
	[137.100, "Meteor-M LRPT", "wxsat"], [137.900, "Meteor-M LRPT", "wxsat"],
	[162.400, 162.550, "NOAA Weather Radio", "nwr"],
	[400.000, 406.000, "Radiosondes (weather balloons)", "sonde"],
	[1694.100, "GOES HRIT", "goes"]
  ] },

{ id: "broadcast", name: "Broadcast", lo: 0.53, hi: 108,
  about: "Commercial and international broadcasters.",
  use: [
	[0.530, 1.700, "AM broadcast", "bcast"],
	[5.900, 6.200, "49 m shortwave broadcast", "bcast"],
	[9.400, 9.900, "31 m shortwave broadcast", "bcast"],
	[11.600, 12.100, "25 m shortwave broadcast", "bcast"],
	[88.000, 108.000, "FM broadcast (RDS)", "bcast"]
  ] },

{ id: "personal", name: "Personal radio", lo: 26.965, hi: 467.7125,
  about: "License-free and lightly licensed services next to the amateur bands.",
  use: [
	[26.965, 27.405, "CB radio", "cb"], [27.185, "CB channel 19", "cb"],
	[462.5625, 467.7125, "FRS and GMRS", "gmrs"]
  ] },

{ id: "science", name: "Science and gadgets", lo: 315, hi: 1420.40575,
  about: "Sensors, gadgets and the sky itself.",
  use: [
	[315.000, "Sensors and key fobs", "ism"], [433.920, "ISM gadgets", "ism"], [915.000, "ISM gadgets and meters", "ism"],
	[1420.40575, "Hydrogen line", "hline"]
  ] }
];
