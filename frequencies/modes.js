// What you can do on a frequency, and how to get it running.
// Each entry: name, what (one paragraph), need (list), steps (list), links [[label, url]].
// "rx: true" means receive only: no license needed and none allows transmitting.

var MODES = {

ft8: {
	name: "FT8",
	what: "The busiest digital mode on HF. Each transmission is 15 seconds long and 50 Hz wide and carries a callsign, a grid square and a signal report. It works far below the noise, so even a small antenna indoors will show you stations across the continent, and on a good day across oceans.",
	need: ["An SSB radio with USB audio and CAT control, or an SDR", "A computer with its clock set to within a second of UTC", "WSJT-X (or JTDX)"],
	steps: [
		"Install WSJT-X and an NTP client such as chrony. Check the clock against time.gov before you start.",
		"In WSJT-X, choose your radio under Settings → Radio and its USB sound card under Settings → Audio.",
		"Pick the band in WSJT-X. It sets the dial frequency for you. The radio should be in USB or DATA-U with a 3 kHz filter.",
		"Leave it receiving for a few minutes. Decodes appear in the Band Activity pane; look yourself up on PSKReporter once you start transmitting.",
		"To make a contact, double-click a station calling CQ. Keep power to 25–50 W and watch for clean audio (ALC at zero)."
	],
	links: [["WSJT-X", "https://wsjt.sourceforge.io/wsjtx.html"], ["PSKReporter map", "https://pskreporter.info/pskmap.html"], ["Digital modes, a visual guide", "/digital-modes/"]]
},

jtty: {
	name: "JTTY",
	what: "A new RTTY-style keyboard mode in WSJT-X (first in 3.2.0-rc1, September 2026). Signals are about 127 Hz wide and there are no fixed transmit periods: like RTTY, anyone can transmit at any time, but with WSJT-X's weak-signal decoding. Several conversations share one dial frequency at different audio offsets. The suggested frequencies are preliminary and may change.",
	need: ["An SSB radio with USB audio and CAT control", "WSJT-X 3.2.0-rc1 or later", "Optional: N1MM Logger+ (it can start WSJT-X in JTTY mode)"],
	steps: [
		"Install a WSJT-X release that includes JTTY and choose Mode → JTTY.",
		"Set the radio to USB or DATA-U on the dial frequency. 14.090 MHz is the main meeting place.",
		"Watch the waterfall: there are no even/odd periods, so find a clear audio offset before you call CQ.",
		"Check the frequency list again before operating; the developers expect it to change."
	],
	links: [["WSJT-X", "https://wsjt.sourceforge.io/wsjtx.html"], ["JTTY frequencies (DXZone)", "https://www.dxzone.com/jtty-frequencies/"]]
},

ft4: {
	name: "FT4",
	what: "FT8's faster cousin: 7.5-second periods and 90 Hz wide, built for contests. A contact takes about 30 seconds instead of a minute and a half. Slightly less sensitive than FT8.",
	need: ["The same setup as FT8", "WSJT-X"],
	steps: [
		"Set up WSJT-X as for FT8, then choose Mode → FT4.",
		"Activity peaks during contest weekends. Check the ARRL and CQ contest calendars.",
		"FT4 is designed for the Hold Tx Freq / Call 1st workflow: let WSJT-X sequence the exchange for you."
	],
	links: [["WSJT-X", "https://wsjt.sourceforge.io/wsjtx.html"], ["PSKReporter map", "https://pskreporter.info/pskmap.html"]]
},

js8: {
	name: "JS8Call",
	what: "Free-text keyboard messaging built on FT8's modulation. You can chat, relay messages through other stations and leave messages in their inbox. Slower than FT8 for contacts, but you can say anything.",
	need: ["The same radio setup as FT8", "JS8Call", "Clock within a second of UTC"],
	steps: [
		"Install JS8Call and set up the radio and sound card the same way as WSJT-X.",
		"Enter your callsign and grid (a 4-character grid is enough), pick the band, and leave it listening.",
		"Stations show up in the call activity list as they heartbeat. Click one and type a message, or send a HB (heartbeat) yourself.",
		"Try @ALLCALL or a group like @HB to see who hears you."
	],
	links: [["JS8Call", "https://js8call.com/"], ["JS8Call source", "https://github.com/js8call/js8call"]]
},

wspr: {
	name: "WSPR",
	what: "Weak Signal Propagation Reporter. Two-minute beacon transmissions, 6 Hz wide, at very low power. Every station that hears you uploads a spot, so WSPR is the best tool there is for seeing exactly where your antenna gets out to, band by band, hour by hour.",
	need: ["An SSB radio or SDR with a sound card interface", "WSJT-X", "Clock within a second of UTC"],
	steps: [
		"In WSJT-X, choose Mode → WSPR and pick the band. Receive-only works with any SDR.",
		"Signals land in a 200 Hz window 1400–1600 Hz above the dial.",
		"To transmit, set a low power (1–5 W is plenty) and a Tx percentage of about 20%. Tick Upload spots.",
		"After a few hours, look at the map on WSPRnet to compare antennas or times of day."
	],
	links: [["WSJT-X", "https://wsjt.sourceforge.io/wsjtx.html"], ["WSPRnet", "https://www.wsprnet.org/"], ["HamSCI", "https://hamsci.org/"]]
},

msk144: {
	name: "MSK144 meteor scatter",
	what: "Bounce signals off the ionized trails of meteors. Pings last a fraction of a second, so MSK144 packs a whole message into 72 ms and repeats it. Best during meteor showers and in the early morning, any day of the year.",
	need: ["A 6 m or 2 m SSB radio", "A horizontal Yagi helps a lot on 2 m; a dipole works on 6 m", "WSJT-X", "Clock within a fraction of a second of UTC"],
	steps: [
		"In WSJT-X, choose Mode → MSK144, T/R 15 s, and the band.",
		"Leave it receiving during a shower. Pings show as short bursts and decode one by one.",
		"Schedule contacts on the Ping Jockey chat, or call CQ during big showers (Perseids, Geminids, Quadrantids).",
		"HamSCI runs meteor-scatter science parties where receive-only stations help."
	],
	links: [["WSJT-X", "https://wsjt.sourceforge.io/wsjtx.html"], ["HamSCI", "https://hamsci.org/"]]
},

q65: {
	name: "Q65",
	what: "A WSJT-X mode for the hardest paths on VHF and up: ionospheric scatter, rain scatter and moonbounce (EME). It averages repeated transmissions so it can decode signals you would never hear.",
	need: ["A VHF/UHF SSB radio", "A directional antenna", "WSJT-X"],
	steps: [
		"Choose Mode → Q65 in WSJT-X. 6 m uses 30-second periods (Q65-30A); EME uses 60 s.",
		"Coordinate skeds on the 6 m or EME chat rooms.",
		"Enable averaging and leave the decoder running over several periods."
	],
	links: [["WSJT-X", "https://wsjt.sourceforge.io/wsjtx.html"]]
},

psk: {
	name: "PSK31",
	what: "Keyboard-to-keyboard chat at about typing speed, in a signal 60 Hz wide. Dozens of conversations fit side by side on the waterfall. Quieter than it once was, but still active.",
	need: ["An SSB radio with a sound card interface", "fldigi"],
	steps: [
		"Install fldigi, set the sound card and rig control, and choose Op Mode → PSK → BPSK31.",
		"Tune the radio to the PSK frequency in USB. Click a trace on the waterfall to read it.",
		"Keep audio drive low. A clean PSK signal is a thin, double line; splatter is easy to see and annoys everyone nearby."
	],
	links: [["fldigi", "http://www.w1hkj.org/"], ["Digital modes, a visual guide", "/digital-modes/"]]
},

rtty: {
	name: "RTTY",
	what: "Radioteletype: 45.45 baud, 170 Hz shift, the 5-bit Baudot code. Old, robust and loud. Mostly heard during RTTY contests, when the bands fill up from end to end.",
	need: ["An SSB radio (FSK or AFSK)", "fldigi, MMTTY or N1MM Logger with a decoder"],
	steps: [
		"In fldigi choose Op Mode → RTTY → 45 baud, 170 shift.",
		"Ham convention is LSB-style (mark above space in RF). If you use USB and see garbage, click Rev.",
		"Click between the two tones on the waterfall to tune. Contest exchanges are short and repeat, so they are easy to follow."
	],
	links: [["fldigi", "http://www.w1hkj.org/"], ["Digital modes, a visual guide", "/digital-modes/"]]
},

cw: {
	name: "CW (Morse code)",
	what: "The original digital mode, and still the best signal-to-noise per watt you can get with a simple radio. Allowed everywhere amateurs can transmit.",
	need: ["Any HF radio with a narrow (500 Hz) filter", "A key or paddle and keyer to send", "fldigi or CW Skimmer to help decode while you learn"],
	steps: [
		"Tune in CW mode with a 500 Hz filter. Listen for CQ and the station's callsign.",
		"Let fldigi's CW decoder or a reverse beacon network spot help you while you learn by ear.",
		"Learn at 20+ wpm character speed with extra spacing (Farnsworth). The CWops CW Academy is free.",
		"Start on the QRP and slow-speed frequencies, where people expect newcomers."
	],
	links: [["fldigi", "http://www.w1hkj.org/"], ["Reverse Beacon Network", "https://www.reversebeacon.net/"], ["CWops CW Academy", "https://cwops.org/cw-academy/"]]
},

qrp: {
	name: "QRP (low power)",
	what: "QRP means 5 W or less on CW and digital modes, 10 W on SSB. These calling frequencies are where QRP operators look for each other. Call slowly, and be patient.",
	need: ["Any HF radio turned down to 5 W, or a QRP kit radio", "A good, resonant antenna (it matters more at low power)"],
	steps: [
		"Listen on the QRP calling frequency, then move off it once you make contact.",
		"Sign /QRP after your call if you like; it helps the other station listen harder.",
		"Try a Parks on the Air or Summits on the Air activation with a small radio and a portable antenna."
	],
	links: [["Parks on the Air", "https://parksontheair.com/"], ["Summits on the Air", "https://www.sota.org.uk/"]]
},

ssb: {
	name: "SSB voice",
	what: "Single sideband voice: the standard way to talk on HF and the VHF weak-signal bands. Below 10 MHz amateurs use lower sideband; above it, upper sideband. 60 meters is the exception and uses upper sideband.",
	need: ["An SSB radio", "A microphone", "An antenna for the band"],
	steps: [
		"Set the mode for the band (LSB below 10 MHz, USB above and on 60 m) and a 2.4–2.7 kHz filter.",
		"Tune slowly until voices sound natural.",
		"Keep your whole signal inside your privileges: on LSB it extends 3 kHz below the dial; on USB, 3 kHz above.",
		"Ask \"Is this frequency in use?\" before you call CQ."
	],
	links: [["ARRL band plan", "https://www.arrl.org/band-plan"]]
},

am: {
	name: "AM voice",
	what: "Amplitude modulation: the way voice was sent before SSB. A friendly community runs vintage and homebrew transmitters on a few calling frequencies, mostly in the evenings.",
	need: ["A radio with an AM mode and a 6 kHz filter", "Patience with a wide signal: AM uses about 6 kHz"],
	steps: [
		"Set the radio to AM with a wide filter and tune to the calling frequency.",
		"Run the carrier at about a quarter of the radio's SSB power rating (25 W on a 100 W radio).",
		"AM nets are informal. Listen first, then join in."
	],
	links: [["AM Window", "https://www.amwindow.org/"]]
},

fm: {
	name: "FM simplex",
	what: "Direct radio-to-radio FM, with no repeater. Short range (a few miles with handhelds, more from high places), but no infrastructure needed. The calling frequency is the first place to try.",
	need: ["Any VHF/UHF FM radio, handheld or mobile"],
	steps: [
		"Tune to the calling frequency, FM, no offset, no tone.",
		"Call: \"[your call] listening\". Once you make contact, move to another simplex frequency.",
		"Get up high. A window or rooftop doubles your range."
	],
	links: [["ARRL band plan", "https://www.arrl.org/band-plan"]]
},

repeater: {
	name: "FM repeaters",
	what: "Repeaters on hilltops and buildings receive on one frequency and retransmit on another, so a handheld can cover a whole metro area. Each has an offset (where you transmit) and usually a CTCSS tone.",
	need: ["Any VHF/UHF FM radio", "The repeater's output frequency, offset and tone"],
	steps: [
		"Look up local repeaters on RepeaterBook (or the RepeaterBook app).",
		"Program the output frequency, the offset (+/-) and the CTCSS tone. CHIRP can do this from a file.",
		"Listen first, then key up: \"[your call] listening\". Join a net to meet people."
	],
	links: [["RepeaterBook", "https://www.repeaterbook.com/"], ["CHIRP", "https://chirpmyradio.com/"]]
},

dv: {
	name: "Digital voice repeaters",
	what: "DMR, D-STAR and System Fusion (C4FM) repeaters carry digital voice, and most are linked over the internet to talkgroups and reflectors around the world.",
	need: ["A radio for the system: DMR, D-STAR or Fusion", "A registered ID (RadioID.net) for DMR and D-STAR", "A codeplug or memory set for local repeaters"],
	steps: [
		"Register for a DMR ID at RadioID.net (it also covers NXDN and D-STAR registration links).",
		"Find local digital repeaters on RepeaterBook and note color code, time slot and talkgroups.",
		"Build a codeplug with your radio's software, or qdmr for many cheap DMR radios.",
		"Start on a local talkgroup and listen before transmitting."
	],
	links: [["RadioID.net", "https://radioid.net/"], ["RepeaterBook", "https://www.repeaterbook.com/"], ["qdmr", "https://github.com/hmatuschek/qdmr"]]
},

freedv: {
	name: "FreeDV digital voice",
	what: "Open-source digital voice for HF. It turns your voice into a 1–2 kHz data signal; when it decodes, there is no static at all.",
	need: ["An SSB radio with a sound card interface", "FreeDV (freedv-gui)", "A headset"],
	steps: [
		"Install FreeDV and set up two sound cards: radio in/out and your headset.",
		"Choose the 700D or 700E mode for HF and tune in USB.",
		"Check the FreeDV Reporter website to see who is on the air right now."
	],
	links: [["FreeDV", "https://freedv.org/"], ["freedv-gui", "https://github.com/freedv/freedv-gui"]]
},

sstv: {
	name: "SSTV",
	what: "Slow-scan television: still pictures sent as audio tones in a voice channel. A picture takes about two minutes. Easy and fun to receive, even with a phone held up to a speaker.",
	need: ["Any radio that can receive SSB (HF) or FM (ISS)", "QSSTV on Linux, MMSSTV on Windows, or Robot36 on a phone"],
	steps: [
		"Tune to the SSTV frequency (USB, or LSB on 80/40 m).",
		"Feed audio to QSSTV. It detects the mode (Scottie 1, Martin 1, PD120…) and draws the picture.",
		"No cable? Hold a phone running Robot36 near the speaker.",
		"Post your pictures, and check ARISS for the next ISS SSTV event."
	],
	links: [["QSSTV (ON4QZ)", "https://www.qsl.net/on4qz/"], ["QSSTV source", "https://github.com/ON4QZ/QSSTV"], ["ARISS", "https://www.ariss.org/"]]
},

dsstv: {
	name: "Digital SSTV",
	what: "Pictures and files sent with an OFDM data signal (HamDRM) instead of analog tones. Error-free pictures when the signal is good enough.",
	need: ["An SSB radio with a sound card interface", "QSSTV (DRM mode) or EasyPal"],
	steps: [
		"Switch QSSTV to its DRM tab and tune USB to the frequency.",
		"Pictures appear once enough segments arrive. Missing pieces can be requested again (BSR)."
	],
	links: [["QSSTV (ON4QZ)", "https://www.qsl.net/on4qz/"]]
},

aprs: {
	name: "APRS",
	what: "Automatic Packet Reporting System: 1200 baud packet carrying positions, weather, telemetry and short messages. Digipeaters and internet gateways (iGates) relay it, and everything shows up on aprs.fi.",
	need: ["Any 2 m FM radio with a sound card interface, an SDR, or an APRS-capable handheld", "Direwolf (software TNC)", "A map client: YAAC, Xastir, or APRSdroid on Android"],
	steps: [
		"Receive first: tune 144.390 FM, run Direwolf on the audio, and watch packets decode.",
		"Add an IGATE line to direwolf.conf to forward what you hear to APRS-IS. That alone is a useful public service.",
		"To beacon, use a sensible path (WIDE1-1,WIDE2-1) and a slow rate (every 10–30 minutes when fixed).",
		"Use a coarse position (an ambiguity setting) if you don't want your exact location on a public map."
	],
	links: [["Direwolf", "https://github.com/wb2osz/direwolf"], ["aprs.fi", "https://aprs.fi/"]]
},

packet: {
	name: "Packet radio",
	what: "AX.25 packet: keyboard connections to bulletin boards (BBS), nodes and other stations. 1200 baud on 2 m, 9600 baud on 70 cm. Quiet in many places, but still used for emergency communications and by enthusiasts.",
	need: ["A 2 m FM radio and a sound card interface", "Direwolf as a KISS TNC", "A terminal (Linux ax25-tools, or QtTermTCP)"],
	steps: [
		"Run Direwolf with KISS enabled, then attach it to the Linux AX.25 stack or a terminal program.",
		"Ask local clubs which BBS or node frequencies are active.",
		"Connect: C <node call>, then type ? for help."
	],
	links: [["Direwolf", "https://github.com/wb2osz/direwolf"], ["ARRL detailed packet frequencies (PDF)", "https://www.arrl.org/files/file/8803051.pdf"]]
},

winlink: {
	name: "Winlink and automatic data stations",
	what: "The FCC sets aside these segments for automatically controlled data stations: unattended Winlink gateways (RMS) that move email over radio using PACTOR, VARA or ARDOP. Keep casual operating out of here; the gateways may not hear you before they transmit.",
	need: ["An SSB radio with a sound card interface", "Pat (Linux/Mac) or Winlink Express (Windows)", "A modem: ardopcf (open source), VARA HF, or a PACTOR modem"],
	steps: [
		"Install Pat and ardopcf, and register your callsign with Winlink by logging in once over the internet.",
		"In Pat, load the RMS list and pick a nearby gateway that supports ARDOP.",
		"Connect, send yourself a message, and check it arrives. That is your emergency email path.",
		"Local clubs and ARES groups often run Winlink check-ins: a good way to practice."
	],
	links: [["Pat", "https://getpat.io/"], ["Winlink", "https://winlink.org/"], ["Pat source", "https://github.com/la5nta/pat"]]
},

ncdxf: {
	name: "NCDXF/IARU beacons",
	what: "Eighteen beacons around the world take turns on five frequencies. Each sends its callsign and four dashes at 100 W, 10 W, 1 W and 100 mW, every three minutes. Hearing which ones you can copy tells you instantly where the band is open.",
	need: ["Any HF receiver in CW mode", "A clock"],
	steps: [
		"Tune to the beacon frequency in CW with a narrow filter.",
		"Use the beacon page to see which station is on now, and count how many of its four dashes you hear.",
		"Or let fldigi, CW Skimmer or the Reverse Beacon Network log them for you."
	],
	links: [["Beacons (which one is on now)", "/beacons/"], ["NCDXF beacon project", "https://www.ncdxf.org/beacon/"]]
},

beacon: {
	name: "Propagation beacons",
	what: "Low-power CW beacons that run around the clock. If you hear one, the band is open to where it is. Most send their callsign and grid square.",
	need: ["Any receiver for the band in CW mode"],
	steps: [
		"Tune slowly through the beacon segment in CW with a narrow filter.",
		"Write down callsigns and look them up to see where the band is open.",
		"On 6 m and 10 m, beacons are often the first sign of a sporadic-E opening."
	],
	links: [["Reverse Beacon Network", "https://www.reversebeacon.net/"]]
},

weak: {
	name: "VHF/UHF weak signal",
	what: "CW and SSB above 50 MHz, using horizontally polarized antennas. Tropospheric ducting, sporadic-E, meteor scatter and aircraft scatter can carry signals hundreds of miles, far beyond FM range.",
	need: ["A multimode (SSB/CW) VHF/UHF radio", "A horizontally polarized antenna: a small Yagi, loop or halo", "WSJT-X for the digital weak-signal modes"],
	steps: [
		"Listen on the calling frequency in USB, especially during contests and openings.",
		"Watch the Hepburn tropo forecast for ducting and DX Maps for sporadic-E.",
		"Try FT8 on the same band: most weak-signal activity on 6 m and 2 m is now digital."
	],
	links: [["Hepburn tropo forecast", "https://www.dxinfocentre.com/tropo.html"], ["DX Maps", "https://www.dxmaps.com/"], ["WSJT-X", "https://wsjt.sourceforge.io/wsjtx.html"]]
},

eme: {
	name: "Moonbounce (EME)",
	what: "Earth-Moon-Earth: bounce your signal off the moon, a 500,000-mile round trip. Big arrays once, but with JT65 and Q65 a single long Yagi and a few hundred watts can work the large stations.",
	need: ["A 2 m or higher multimode radio and an amplifier", "A directional antenna with azimuth and elevation control", "WSJT-X (Q65, JT65)"],
	steps: [
		"Start by listening when the moon is up: big EME stations are easy to copy.",
		"Use the WSJT-X Astronomical Data window for Doppler and moon position.",
		"Find schedules on the HB9Q EME logger, or call CQ during the ARRL EME contest."
	],
	links: [["WSJT-X", "https://wsjt.sourceforge.io/wsjtx.html"]]
},

sat: {
	name: "Amateur satellites",
	what: "Low-orbit satellites with FM repeaters or linear transponders pass overhead several times a day. A pass lasts about ten minutes and covers stations a couple of thousand miles apart.",
	need: ["A dual-band radio (FM satellites) or two SSB radios / a full-duplex radio (linear satellites)", "A handheld Yagi such as an Arrow or Elk", "Pass predictions: Gpredict, heavens-above or an app"],
	steps: [
		"Check AMSAT's status page for which satellites are working.",
		"Predict passes with Gpredict and pick one high in the sky.",
		"Listen first. On FM, adjust for Doppler: tune the downlink a few kHz higher at the start of the pass and lower at the end.",
		"Make short exchanges: callsign and grid square."
	],
	links: [["AMSAT status", "https://www.amsat.org/status/"], ["Gpredict", "https://github.com/csete/gpredict"], ["SatNOGS", "https://satnogs.org/"]]
},

iss: {
	name: "International Space Station",
	what: "The ISS carries amateur stations: a voice repeater, an APRS digipeater, scheduled school contacts and SSTV picture events. Anyone with a scanner can hear it; licensed amateurs can work it.",
	need: ["A 2 m FM radio or scanner (a handheld works)", "Pass times from heavens-above or an app", "For SSTV: QSSTV or Robot36"],
	steps: [
		"Look up the next visible pass and the current mode on ARISS's news page.",
		"Listen on the downlink during the pass. Signals are loud from directly overhead.",
		"During SSTV events, record the audio and decode pictures afterwards if you like.",
		"Report reception of SSTV to the ARISS SSTV gallery."
	],
	links: [["ARISS", "https://www.ariss.org/"], ["Heavens-Above", "https://www.heavens-above.com/"], ["QSSTV (ON4QZ)", "https://www.qsl.net/on4qz/"]]
},

atv: {
	name: "Amateur television (ATV)",
	what: "Real video on the air: analog NTSC or digital DVB-S/DVB-T, often through ATV repeaters. Wide signals, so it lives in the wide parts of 70 cm and up.",
	need: ["A DVB-S receiver (a cheap satellite set-top box can work) or an analog TV", "A transmitter: a Portsdown or a DATV Express board", "A directional antenna"],
	steps: [
		"Ask local clubs whether an ATV repeater is near you.",
		"Receive first with an SDR or set-top box tuned to its output.",
		"The British Amateur Television Club's Portsdown project is the usual way to build a DATV station."
	],
	links: [["BATC", "https://batc.org.uk/"]]
},

mesh: {
	name: "AREDN mesh networking",
	what: "Amateur Radio Emergency Data Network: off-the-shelf Wi-Fi routers reflashed to run under Part 97 on amateur frequencies, with more power and bigger antennas. Nodes link into a self-healing IP network for chat, video and services; some areas link over the internet with tunnels.",
	need: ["A supported router or radio (MikroTik, Ubiquiti, GL.iNet)", "AREDN firmware", "A clear line of sight to another node, or a tunnel"],
	steps: [
		"Check the AREDN supported-device list and flash the firmware.",
		"Set your node name to your callsign plus a suffix, and pick the band and channel your local mesh uses.",
		"No neighbors yet? Ask a mesh group for a tunnel so you can see the network.",
		"Remember Part 97 rules: no encryption, identify by callsign (the node does it for you)."
	],
	links: [["AREDN", "https://www.arednmesh.org/"]]
},

meshtastic: {
	name: "Meshtastic (LoRa)",
	what: "Cheap LoRa radios that form a text-messaging mesh. Most people run them license-free under Part 15 in the 902–928 MHz ISM band; licensed amateurs can turn on \"licensed mode\" for more power but must give up encryption.",
	need: ["A Meshtastic device (Heltec, LILYGO, RAK WisBlock)", "The Meshtastic phone app"],
	steps: [
		"Flash Meshtastic from the web flasher and pair the phone app over Bluetooth.",
		"Keep the default US LongFast preset to talk with the most nodes.",
		"Put the node up high: range is all about line of sight."
	],
	links: [["Meshtastic", "https://meshtastic.org/"], ["Hops (a Meshtastic bot)", "/hops/"]]
},

lf: {
	name: "LF and MF experimenting",
	what: "The lowest amateur bands. Wavelengths are so long that any practical antenna is tiny by comparison, so stations use large loading coils and very slow modes like WSPR, FST4W and QRSS. Ground-wave and night-time sky-wave paths reach hundreds to thousands of miles.",
	need: ["A transverter or a radio that covers the band (many do on receive)", "A large antenna: a long wire or tall vertical with a loading coil", "WSJT-X (WSPR, FST4W) or Argo for QRSS"],
	steps: [
		"Receive first. Many modern radios and SDRs tune down this far.",
		"Before transmitting, notify the Utilities Technology Council at least 30 days ahead. You may not transmit within 1 km of a power line carrying power-line-carrier signals.",
		"Watch the EIRP limit: it is small, and your antenna efficiency is even smaller.",
		"WSPR is the best way to see if anyone hears you."
	],
	links: [["UTC PLC notification", "https://utc.org/plc-database-amateur-notification-process/"], ["WSJT-X", "https://wsjt.sourceforge.io/wsjtx.html"]]
},

experimental: {
	name: "Experimental and wideband",
	what: "Room to build something new: wideband data, new modulation, high-speed links. Part 97 gives amateurs a lot of freedom above 50 MHz, especially on the microwave bands.",
	need: ["An SDR transmitter or transverter", "Test equipment: at least a spectrum view of your signal"],
	steps: [
		"Check the segment's FCC rules and any sharing requirements.",
		"Find the local band plan coordinator; microwave activity is local and small.",
		"Ask the ARRL microwave and VHF groups what's active in your area."
	],
	links: [["ARRL band plan", "https://www.arrl.org/band-plan"]]
},

microwave: {
	name: "Microwave weak signal",
	what: "CW and SSB on the microwave bands, usually from hilltops and rover vehicles during contests. Transverters turn an HF or 2 m radio into a microwave station; distances of 100+ miles are routine with dishes.",
	need: ["A transverter with a 2 m or 28 MHz IF radio", "A dish or horn antenna", "A stable frequency reference (GPSDO)"],
	steps: [
		"Get on the regional microwave group's mailing list; most activity is scheduled.",
		"Start on 10 GHz, the most active microwave band, at a local contest.",
		"Lock your transverter to GPS so stations can find you on the calling frequency."
	],
	links: [["ARRL band plan", "https://www.arrl.org/band-plan"]]
},

rc: {
	name: "Radio control",
	what: "Licensed amateurs can fly and drive models on these 6 m channels without the crowding of the license-free bands.",
	need: ["A 6 m RC transmitter and receiver set", "Your callsign on the transmitter"],
	steps: ["Pick a channel, tag the transmitter with your callsign, and check with the local club which channels are in use."],
	links: [["ARRL band plan", "https://www.arrl.org/band-plan"]]
},

contest: {
	name: "Contests",
	what: "Weekend operating events where everyone tries to make as many contacts as possible. Bands that seem dead come alive. A great way to fill a log and test a station.",
	need: ["Any station", "Logging software such as N1MM Logger+ or a simple web logger"],
	steps: ["Check the WA7BNM contest calendar for this weekend.", "Learn the exchange, then search and pounce: tune, listen and call stations who are calling CQ."],
	links: [["WA7BNM contest calendar", "https://www.contestcalendar.com/"]]
},

dx: {
	name: "DX windows",
	what: "Stretches of band where operators listen for long-distance (DX) stations. Keep local chatter out so weak signals from far away can get through.",
	need: ["Any station for the band"],
	steps: ["Listen more than you transmit.", "Use a DX cluster or the Reverse Beacon Network to see who is on.", "When a DX station works split, call on their listening frequency, never on top of them."],
	links: [["Reverse Beacon Network", "https://www.reversebeacon.net/"], ["DX Summit", "https://www.dxsummit.fi/"]]
},

nets: {
	name: "Nets and emergency traffic",
	what: "Scheduled on-air meetings. Net control runs a list of check-ins. Some handle formal message traffic; others are social. Some frequencies are informally kept clear for emergency and maritime nets.",
	need: ["Any station for the band"],
	steps: ["Find a net's schedule on its club or ARRL section page.", "Listen to a full session before checking in.", "When net control calls for check-ins, give your callsign phonetically, once."],
	links: [["ARRL nets", "https://www.arrl.org/resources/nets"]]
},

// ---------- receive only ----------

sdr: {
	name: "Getting started with an SDR",
	rx: true,
	what: "A software-defined radio dongle and a laptop will receive almost everything on this page. Start with SDR++ or GQRX to look around, then use the decoders listed for each signal.",
	need: ["An RTL-SDR Blog V4 (about $40, 500 kHz–1.7 GHz) or an Airspy, SDRplay or HackRF", "A wideband antenna, or a simple dipole cut for the band"],
	steps: ["Install SDR++ and find the signal on the waterfall.", "Then run the dedicated decoder for that signal, usually from the command line, against the same dongle."],
	links: [["RTL-SDR Blog quick start", "https://www.rtl-sdr.com/qsg"], ["SDR++", "https://github.com/AlexandreRouma/SDRPlusPlus"]]
},

time: {
	name: "Time and frequency stations",
	rx: true,
	what: "WWV (Colorado) and WWVH (Hawaii) broadcast time ticks, voice announcements and propagation alerts around the clock. Hearing them tells you which bands are open; their carriers are accurate enough to calibrate your radio.",
	need: ["Any shortwave receiver in AM mode"],
	steps: [
		"Tune in AM and listen for the ticks and the voice announcement each minute.",
		"Try each frequency: whichever you hear best shows you the open band.",
		"To calibrate, tune USB 1 kHz below the carrier and match the 1 kHz tone, or zero-beat the carrier.",
		"HamSCI's Personal Space Weather Station project uses WWV to study the ionosphere."
	],
	links: [["NIST WWV", "https://www.nist.gov/pml/time-and-frequency-division/time-distribution/radio-station-wwv"], ["HamSCI", "https://hamsci.org/"]]
},

adsb: {
	name: "ADS-B aircraft tracking",
	rx: true,
	what: "Airliners broadcast their position, altitude and speed on 1090 MHz every second. A $40 SDR and a small antenna in a window will track planes 100+ miles away on a live map.",
	need: ["An RTL-SDR (a 1090 MHz filtered dongle is best)", "A 1090 MHz antenna (a quarter-wave ground plane is 6.9 cm tall)", "readsb and tar1090"],
	steps: [
		"Install readsb and tar1090 (wiedehopf's scripts do both on Debian or a Raspberry Pi).",
		"Open http://localhost/tar1090 and watch planes appear.",
		"Feed ADS-B Exchange or another aggregator if you'd like to share."
	],
	links: [["readsb", "https://github.com/wiedehopf/readsb"], ["tar1090", "https://github.com/wiedehopf/tar1090"], ["ADS-B Exchange", "https://www.adsbexchange.com/"]]
},

uat: {
	name: "UAT (978 MHz)",
	rx: true,
	what: "In the US, small aircraft below 18,000 feet often use UAT on 978 MHz instead of 1090 MHz ADS-B. Ground stations also send free weather (FIS-B) and traffic on it.",
	need: ["A second RTL-SDR (978 MHz)", "dump978-fa or the sdr-enthusiasts Docker image"],
	steps: ["Run a UAT decoder alongside your 1090 MHz setup and feed it into tar1090 for one combined map."],
	links: [["docker-dump978", "https://github.com/sdr-enthusiasts/docker-dump978"]]
},

acars: {
	name: "ACARS and VDL2",
	rx: true,
	what: "Airliners and airline operations exchange short text messages: position reports, weather, gate requests, maintenance. ACARS is the original AM data link at 2400 bps; VDL Mode 2 is the newer, faster one.",
	need: ["An RTL-SDR", "An airband or wideband antenna", "acarsdec and dumpvdl2"],
	steps: [
		"Run acarsdec on several ACARS frequencies at once (it can cover up to eight inside the dongle's bandwidth).",
		"Run dumpvdl2 on 136.975 MHz for VDL2.",
		"Feed airframes.io to see messages from receivers everywhere."
	],
	links: [["acarsdec", "https://github.com/f00b4r0/acarsdec"], ["dumpvdl2", "https://github.com/szpajder/dumpvdl2"], ["airframes.io", "https://airframes.io/"]]
},

hfdl: {
	name: "HFDL (HF data link)",
	rx: true,
	what: "Aircraft over oceans and remote areas use HF Data Link to send position reports and messages through ground stations around the world. Decoding it shows you planes far beyond VHF range, and it is a good propagation indicator.",
	need: ["An HF SDR (RTL-SDR V4, Airspy HF+, SDRplay) or an HF radio with a sound card", "dumphfdl"],
	steps: ["Install dumphfdl and point it at several HFDL frequencies at once.", "Watch decoded positions in its output, or feed airframes.io."],
	links: [["dumphfdl", "https://github.com/szpajder/dumphfdl"], ["airframes.io", "https://airframes.io/"]]
},

air: {
	name: "Aviation voice",
	rx: true,
	what: "Pilots and controllers talk in AM on 118–137 MHz. Listening to a local tower or approach control is easy and addictive.",
	need: ["A scanner, an SDR, or a handheld with airband receive"],
	steps: ["Look up the frequencies for your local airports (tower, approach, ATIS) on the FAA chart supplement or LiveATC.", "Tune in AM mode with a narrow squelch."],
	links: [["LiveATC", "https://www.liveatc.net/"]]
},

ais: {
	name: "AIS ship tracking",
	rx: true,
	what: "Ships broadcast their name, position, course and speed on two marine VHF channels. Near a harbor or coast, an SDR can show you every vessel around.",
	need: ["An RTL-SDR", "A marine VHF or 2 m antenna (2 m antennas work well)", "AIS-catcher"],
	steps: ["Install AIS-catcher and run it with its built-in web map (-N 8100).", "Open http://localhost:8100 and watch ships appear.", "Share data with aggregators if you like."],
	links: [["AIS-catcher", "https://github.com/jvde-github/AIS-catcher"]]
},

marine: {
	name: "Marine VHF",
	rx: true,
	what: "Boats, the Coast Guard, bridges and harbor traffic talk in FM on 156–162 MHz. Channel 16 (156.800) is the calling and distress channel.",
	need: ["Any VHF receiver or scanner"],
	steps: ["Listen on channel 16, then on the working channels you hear stations switch to (channel 13 for bridge-to-bridge, 22A for the Coast Guard)."],
	links: []
},

wxfax: {
	name: "HF weather fax",
	rx: true,
	what: "The US Coast Guard broadcasts marine weather charts by radiofax on HF. They decode into real surface analysis and forecast maps.",
	need: ["An HF receiver or SDR in USB", "fldigi (WEFAX mode)"],
	steps: ["Tune USB 1.9 kHz below the listed frequency.", "In fldigi choose Op Mode → WEFAX → WEFAX-IOC576 and let it auto-start on the APT tones.", "Check the NWS radiofax schedule for what is broadcast when."],
	links: [["NWS radiofax schedules", "https://www.weather.gov/marine/radiofax_charts"], ["fldigi", "http://www.w1hkj.org/"]]
},

nwr: {
	name: "NOAA Weather Radio",
	rx: true,
	what: "Continuous local weather broadcasts on seven channels, with SAME digital alert headers that weather radios use to wake up for warnings.",
	need: ["Any VHF receiver or SDR", "multimon-ng to decode SAME alert headers"],
	steps: ["Tune the strongest of the seven channels in narrow FM.", "Pipe the audio to multimon-ng -a EAS to decode alert headers as they arrive."],
	links: [["NOAA Weather Radio", "https://www.weather.gov/nwr/"], ["multimon-ng", "https://github.com/EliasOenal/multimon-ng"]]
},

wxsat: {
	name: "Weather satellite pictures (LRPT)",
	rx: true,
	what: "Russian Meteor-M satellites send live pictures of the Earth below them in LRPT as they pass. NOAA's older APT satellites were retired in 2025, so Meteor is now the low-orbit picture source on 137 MHz.",
	need: ["An RTL-SDR", "A V-dipole or QFH antenna for 137 MHz (easy to build)", "SatDump"],
	steps: [
		"Build a V-dipole: two 53 cm elements at 120°, lying horizontal and pointed north-south.",
		"Predict Meteor-M passes with SatDump's scheduler or Gpredict.",
		"Record and decode the pass live in SatDump's LRPT pipeline. You get visible and infrared images."
	],
	links: [["SatDump", "https://github.com/SatDump/SatDump"]]
},

goes: {
	name: "GOES geostationary weather",
	rx: true,
	what: "GOES-East and GOES-West sit still in the sky and send full-disk images, weather products and EMWIN text on 1694.1 MHz around the clock. You need a small dish, but nothing moves once it's aimed.",
	need: ["A 1 m (or larger) dish or a grid antenna", "An LNA and filter for 1.69 GHz (the Nooelec SAWbird+ GOES is common)", "An RTL-SDR or Airspy", "SatDump or goestools"],
	steps: ["Aim the dish at the GOES satellite you can see.", "Run SatDump's GOES HRIT pipeline and adjust the dish for the best signal quality.", "Images assemble every 10–15 minutes."],
	links: [["SatDump", "https://github.com/SatDump/SatDump"]]
},

sonde: {
	name: "Weather balloon radiosondes",
	rx: true,
	what: "The National Weather Service launches weather balloons twice a day from about 90 US sites. Each sonde transmits its position and readings as it climbs to 100,000 feet and then lands somewhere, often recoverable.",
	need: ["An RTL-SDR", "A 70 cm antenna", "radiosonde_auto_rx on a Raspberry Pi or Linux box"],
	steps: ["Install radiosonde_auto_rx and set your coarse station position.", "It scans 400–406 MHz, finds sondes and uploads to SondeHub.", "Check SondeHub's predictor to see where a sonde will land if you want to go chase it."],
	links: [["radiosonde_auto_rx", "https://github.com/projecthorus/radiosonde_auto_rx"], ["SondeHub", "https://sondehub.org/"]]
},

ism: {
	name: "433 MHz gadgets",
	rx: true,
	what: "Weather stations, tire-pressure sensors, doorbells, utility meters and remote thermometers broadcast short data bursts on 433.92 MHz (and 315 and 915 MHz in the US). rtl_433 knows hundreds of them.",
	need: ["An RTL-SDR", "rtl_433"],
	steps: ["Run rtl_433 and leave it for a while; it prints every device it recognizes.", "Send the output to MQTT or Home Assistant to graph your neighborhood's weather sensors."],
	links: [["rtl_433", "https://github.com/merbanan/rtl_433"]]
},

hline: {
	name: "Hydrogen line radio astronomy",
	rx: true,
	what: "Neutral hydrogen in our galaxy glows at 1420.405 MHz. With a small dish or horn and an SDR you can detect the Milky Way's spiral arms and measure their rotation from the Doppler shift.",
	need: ["A small dish or a homemade horn antenna", "A hydrogen-line LNA and filter", "An RTL-SDR or Airspy", "Software that averages spectra (Virgo, or GNU Radio)"],
	steps: ["Point the antenna at the galactic plane (Cygnus or Cassiopeia from the Northern Hemisphere) and at an empty patch of sky for comparison.", "Integrate for minutes, subtract the cold-sky spectrum, and look for the bump near 1420.4 MHz."],
	links: [["Virgo spectrometer", "https://github.com/0xCoto/Virgo"]]
},

bcast: {
	name: "Broadcast radio",
	rx: true,
	what: "AM, FM and shortwave broadcasters. FM stations also send RDS data (station name, song titles); shortwave carries stations from around the world, some in digital DRM.",
	need: ["Any receiver or SDR"],
	steps: ["For RDS, SDR++ decodes it in its WFM mode, or use redsea on the command line.", "For shortwave, check the broadcaster schedules and listen in the evening."],
	links: [["SDR++", "https://github.com/AlexandreRouma/SDRPlusPlus"]]
},

cb: {
	name: "CB radio",
	rx: true,
	what: "Citizens Band: 40 channels just below 10 meters, no license needed. Channel 19 is the truckers' channel, and when 10 meters is open, so is CB, with long-distance skip.",
	need: ["Any receiver that covers 27 MHz, or a CB radio"],
	steps: ["Listen on channel 19 (27.185 MHz) in AM, and on channel 38 LSB for long-distance SSB."],
	links: []
},

gmrs: {
	name: "FRS and GMRS",
	rx: true,
	what: "Family Radio Service (license-free) and GMRS (a simple family license, no test) share 22 channels at 462 and 467 MHz. GMRS also has repeaters.",
	need: ["An FRS or GMRS radio, or any UHF receiver"],
	steps: ["GMRS licenses are $35 for 10 years and cover your family. Look up local GMRS repeaters on RepeaterBook."],
	links: [["RepeaterBook", "https://www.repeaterbook.com/"]]
}

};
