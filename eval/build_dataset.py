"""Deterministic builder for backend/data/corpus.jsonl, eval/calibration.jsonl (40), and eval/test.jsonl (120)."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.config import load_config


def build_corpus_documents() -> list[dict]:
    """Return grounded technical & scientific corpus chunks for Multi-Hop RAG evaluation."""
    return [
        {
            "doc_id": "doc_01",
            "title": "Lumora-7 Optical Waveguide Spec (synthetic reference device)",
            "domain": "wearable_hardware",
            "text": (
                "The Lumora-7 smart-glasses headset (a fictional reference device) uses a dual-layer diffractive waveguide "
                "operating at a peak luminance of 1,450 nits and a 42-degree diagonal field of view. "
                "Its onboard BLE 5.3 telemetry link limits raw audio packet frames to 18 KB per burst."
            ),
        },
        {
            "doc_id": "doc_02",
            "title": "Lumora-7 Power & Thermal Envelope (synthetic reference device)",
            "domain": "wearable_hardware",
            "text": (
                "Under continuous voice-and-vision streaming, the Lumora-7 lithium-polymer cell (410 mAh) "
                "draws 680 mW, yielding 2.2 hours of runtime before thermal throttling engages at 41.5 C. "
                "To keep total latency under 500 ms on wearable clients, network round-trips must stay below 320 ms."
            ),
        },
        {
            "doc_id": "doc_03",
            "title": "Embedded Qdrant Hybrid Index Tuning",
            "domain": "retrieval_systems",
            "text": (
                "NeuroRoute stores dense BAAI/bge-small-en-v1.5 vectors (384 dimensions) alongside BM25 sparse "
                "vectors inside an embedded local SSD Qdrant collection named neuroroute_corpus. "
                "Reciprocal Rank Fusion (RRF) merges dense and sparse candidate lists with k=60."
            ),
        },
        {
            "doc_id": "doc_04",
            "title": "Corrective RAG (CRAG) Threshold Calibration",
            "domain": "retrieval_systems",
            "text": (
                "In the CRAG verifier stage, retrieved chunks scoring >= 0.72 cosine-lexical agreement are graded "
                "Correct, scores in [0.45, 0.72) are graded Ambiguous, and scores below 0.45 are graded Incorrect. "
                "Ambiguous or Incorrect grades trigger query reformulation or escalation to Tier 2/3 reasoning."
            ),
        },
        {
            "doc_id": "doc_05",
            "title": "Microgrid Battery Storage Dispatch Rules",
            "domain": "energy_systems",
            "text": (
                "The Solara-9 campus microgrid pairs a 2.4 MWh LFP battery bank with a 900 kW rooftop solar array. "
                "Peak-shaving mode discharges the LFP bank whenever campus load exceeds 750 kW between 17:00 and 21:00."
            ),
        },
        {
            "doc_id": "doc_06",
            "title": "Solara-9 Islanding & Inverter Protections",
            "domain": "energy_systems",
            "text": (
                "During utility grid brownouts below 0.88 per-unit voltage, the Solara-9 static transfer switch "
                "isolates the microgrid within 12 ms. Minimum reserve state-of-charge (SoC) for hospital feeder support "
                "is locked at 25% of nameplate capacity."
            ),
        },
        {
            "doc_id": "doc_07",
            "title": "Zero-Copy Ring Buffer Architecture",
            "domain": "systems_engineering",
            "text": (
                "The Cobalt-TX packet logger uses a lock-free single-producer single-consumer ring buffer aligned "
                "to 64-byte cache lines to eliminate false sharing across CPU cores. Default slot capacity is 8,192 frames."
            ),
        },
        {
            "doc_id": "doc_08",
            "title": "Cobalt-TX Crash Recovery Checkpoints",
            "domain": "systems_engineering",
            "text": (
                "Every 250 ms, Cobalt-TX flushes dirty ring buffer descriptors to an append-only WAL segment on NVMe SSD. "
                "On unexpected power loss, replay scans backward from the latest CRC32C footer to recover uncommitted frames."
            ),
        },
        {
            "doc_id": "doc_09",
            "title": "CryoSat-B Orbital Attitude Actuators",
            "domain": "aerospace",
            "text": (
                "CryoSat-B stabilizes pitch and roll using three orthogonal reaction wheels spinning up to 4,800 RPM, "
                "supplemented by cold-gas nitrogen thrusters for momentum dumping every 14 orbits."
            ),
        },
        {
            "doc_id": "doc_10",
            "title": "CryoSat-B Ka-Band Downlink Windows",
            "domain": "aerospace",
            "text": (
                "CryoSat-B transmits altimetry telemetry over Ka-band at 26.5 GHz with a raw downlink rate of 320 Mbps "
                "during 9-minute passes over the Svalbard ground station."
            ),
        },
        {
            "doc_id": "doc_11",
            "title": "Clinical Sepsis Early Warning Protocol",
            "domain": "clinical_ops",
            "text": (
                "WardPulse v4 flags high-risk sepsis escalation when a patient exhibits lactate >= 2.2 mmol/L alongside "
                "a qSOFA score >= 2 within a 60-minute rolling window."
            ),
        },
        {
            "doc_id": "doc_12",
            "title": "WardPulse Antibiotic Stewardship Window",
            "domain": "clinical_ops",
            "text": (
                "Once WardPulse v4 triggers a red sepsis alert, broad-spectrum empiric antimicrobial infusion must begin "
                "within 45 minutes after drawing two peripheral blood culture sets."
            ),
        },
        {
            "doc_id": "doc_13",
            "title": "PostgreSQL B-Tree vs BRIN Partitioning",
            "domain": "databases",
            "text": (
                "Append-only IoT sensor tables exceeding 500 million rows use daily range partitions indexed by BRIN "
                "with pages_per_range=32, cutting index footprint by 97% compared to B-Tree indexes."
            ),
        },
        {
            "doc_id": "doc_14",
            "title": "IoT Telemetry Vacuum & Retention Policy",
            "domain": "databases",
            "text": (
                "Partitions older than 90 days are detached concurrently and archived as Zstandard-compressed Parquet "
                "objects on S3-compatible object storage before local partition drop."
            ),
        },
        {
            "doc_id": "doc_15",
            "title": "Post-Quantum ML-KEM Handshake Budget",
            "domain": "security",
            "text": (
                "Atlas-TLS 1.3 hybrid key exchange combines X25519 with ML-KEM-768, adding 1,184 bytes to ClientHello "
                "and 1,088 bytes to ServerHello while preserving forward secrecy."
            ),
        },
        {
            "doc_id": "doc_16",
            "title": "Atlas-TLS Session Resumption & Anti-Replay",
            "domain": "security",
            "text": (
                "To prevent 0-RTT replay attacks on mutating REST endpoints, Atlas-TLS disables early data for POST/PUT/DELETE "
                "requests and enforces single-use ticket nonces cached in Redis for 120 seconds."
            ),
        },
        {
            "doc_id": "doc_17",
            "title": "Agritech Hydroponic Nutrient Loop",
            "domain": "agritech",
            "text": (
                "GreenGrid Tower-C maintains leafy-green electrical conductivity (EC) between 1.6 and 2.0 mS/cm and pH "
                "between 5.8 and 6.2 using dual peristaltic dosing pumps."
            ),
        },
        {
            "doc_id": "doc_18",
            "title": "GreenGrid Dissolved Oxygen & Chiller Control",
            "domain": "agritech",
            "text": (
                "Reservoir water temperature in Tower-C is chilled to 19.5 C so dissolved oxygen stays above 8.0 mg/L, "
                "preventing Pythium root rot during high-ambient summer afternoons."
            ),
        },
        {
            "doc_id": "doc_19",
            "title": "ONNX Runtime CPU Thread Affinity",
            "domain": "ml_systems",
            "text": (
                "On 2-vCPU EC2 instances (t3.medium), NeuroRoute sets ONNX Runtime intra_op_num_threads=2 and "
                "inter_op_num_threads=1 with GraphOptimizationLevel.ORT_ENABLE_ALL to hold classifier latency under 8 ms."
            ),
        },
        {
            "doc_id": "doc_20",
            "title": "Contextual Bandit Reward Normalization",
            "domain": "ml_systems",
            "text": (
                "NeuroRoute's LinUCB bandit updates arm parameters using Score = lambda * quality_reward - normalized_cost, "
                "where normalized_cost divides actual USD spend by the Tier-3 reference ceiling of $0.005 per query."
            ),
        },
        {
            "doc_id": "doc_21",
            "title": "Caddy Reverse Proxy SSE Streaming Config",
            "domain": "cloud_infra",
            "text": (
                "Caddy terminates TLS 1.3 via Let's Encrypt and proxies /v1/infer to Uvicorn on port 8000 with "
                "flush_interval -1 so server-sent event frames stream immediately without response buffering."
            ),
        },
        {
            "doc_id": "doc_22",
            "title": "Cloudflare Pages Static Edge CORS Policy",
            "domain": "cloud_infra",
            "text": (
                "The static Next.js export hosted on Cloudflare Pages communicates with the EC2 Caddy origin using "
                "NEXT_PUBLIC_API_URL and requires explicit Access-Control-Allow-Origin headers for GET and POST."
            ),
        },
        {
            "doc_id": "doc_23",
            "title": "Railway Predictive Brake Wear Telemetry",
            "domain": "transit_iot",
            "text": (
                "MetroRail bogie sensors sample brake pad thickness via eddy-current probes at 20 Hz and trigger "
                "Level-2 depot inspection when remaining pad thickness drops below 4.5 mm."
            ),
        },
        {
            "doc_id": "doc_24",
            "title": "MetroRail Axle Bearing Acoustic Thresholds",
            "domain": "transit_iot",
            "text": (
                "Trackside acoustic arrays flag inner-race spalling on MetroRail axles whenever kurtosis exceeds 5.8 "
                "at train speeds above 60 km/h, scheduling wheelset swap within 72 operating hours."
            ),
        },
        {
            "doc_id": "doc_25",
            "title": "Lithium Recycling Black-Mass Leaching",
            "domain": "materials",
            "text": (
                "Hydrometallurgical recovery at VoltaCycle dissolves shredded cathode black mass in 2.0 M sulfuric acid "
                "plus 4% hydrogen peroxide at 65 C, achieving 98.4% cobalt and nickel extraction."
            ),
        },
        {
            "doc_id": "doc_26",
            "title": "VoltaCycle Lithium Carbonate Precipitation",
            "domain": "materials",
            "text": (
                "After solvent extraction removes cobalt and nickel impurities, sodium carbonate is added at 90 C "
                "to precipitate battery-grade lithium carbonate at 99.6% purity."
            ),
        },
        {
            "doc_id": "doc_27",
            "title": "Subsea ROV Fiber Tether Attenuation",
            "domain": "marine_robotics",
            "text": (
                "The Nereus-4 ROV uses a 3,500-meter armored single-mode optical tether with 0.22 dB/km attenuation "
                "at 1550 nm to carry dual 4K sonar and HD optical feeds."
            ),
        },
        {
            "doc_id": "doc_28",
            "title": "Nereus-4 Syntactic Foam Buoyancy Trim",
            "domain": "marine_robotics",
            "text": (
                "Rated to 4,000 meters depth, Nereus-4 maintains +14 kg positive buoyancy via hollow glass-microsphere "
                "syntactic foam so tether severance allows passive surface ascent."
            ),
        },
        {
            "doc_id": "doc_29",
            "title": "OpenTelemetry GenAI Span Attribute Standard",
            "domain": "observability",
            "text": (
                "NeuroRoute records gen_ai.request.model, gen_ai.system, input_tokens, output_tokens, latency_ms, "
                "and cost_usd on every DAG execution span before flushing asynchronously to SQLite traces.db."
            ),
        },
        {
            "doc_id": "doc_30",
            "title": "Category-Aware Semantic Cache Eviction",
            "domain": "observability",
            "text": (
                "Prompt-hash and category-aware semantic cache entries in traces.db enforce a 24-hour TTL (86,400 s) "
                "and require matching domain category and budget preset before returning cache_hit=true."
            ),
        },
    ]


def build_all_queries() -> dict[str, list[dict]]:
    """Build 160 deterministic stratified queries (40 per domain) across 4 domains."""
    factual_items = [
        ("What is the chemical symbol for gold?", "Au"),
        ("Which data structure operates in First-In, First-Out (FIFO) order?", "Queue"),
        ("What HTTP status code indicates a resource was successfully created?", "201"),
        ("Who proposed the laws of planetary motion in the early 17th century?", "Johannes Kepler"),
        ("What is the default port number for HTTPS traffic?", "443"),
        ("In binary, what decimal value does 10110 represent?", "22"),
        ("Which gas makes up approximately 78% of Earth's atmosphere?", "Nitrogen"),
        ("What does DNS stand for in computer networking?", "Domain Name System"),
        ("What is the time complexity of binary search on a sorted array of size n?", "O(log n)"),
        ("Which organ in the human body produces insulin?", "Pancreas"),
        ("What is the SI unit of electrical resistance?", "Ohm"),
        ("Which protocol guarantees ordered, reliable byte-stream delivery over IP?", "TCP"),
        ("What is the capital city of Japan?", "Tokyo"),
        ("In Python, which keyword defines an anonymous single-expression function?", "lambda"),
        ("What planet in our solar system has the largest ring system?", "Saturn"),
        ("What does SQL stand for?", "Structured Query Language"),
        ("How many bits are in an IPv4 address?", "32"),
        ("Which physicist formulated the uncertainty principle in quantum mechanics?", "Werner Heisenberg"),
        ("What is the boiling point of water at standard atmospheric pressure in Celsius?", "100"),
        ("Which HTTP method is defined as idempotent for replacing a target resource?", "PUT"),
        ("What is the powerhouse organelle responsible for ATP synthesis in eukaryotic cells?", "Mitochondrion"),
        ("Which sorting algorithm has O(n log n) worst-case time complexity and uses divide-and-conquer merging?", "Merge sort"),
        ("What is the atomic number of carbon?", "6"),
        ("In Git, which command creates a new branch without switching to it?", "git branch <name>"),
        ("Which layer of the OSI model handles routing packets across networks?", "Network layer (Layer 3)"),
        ("What is the standard acceleration due to gravity on Earth in m/s^2?", "9.81"),
        ("Which programming language introduced the borrow checker for memory safety without GC?", "Rust"),
        ("What is the square root of 144?", "12"),
        ("Which continent has the largest land area?", "Asia"),
        ("What does ACID stand for in relational database transactions?", "Atomicity, Consistency, Isolation, Durability"),
        ("Which blood type is known as the universal red blood cell donor?", "O negative"),
        ("What is the primary key constraint purpose in a relational table?", "Uniquely identify each row"),
        ("Which scientist discovered penicillin in 1928?", "Alexander Fleming"),
        ("What is the default port for PostgreSQL?", "5432"),
        ("In trigonometry, what is sin(90 degrees)?", "1"),
        ("Which Linux command displays currently running processes dynamically?", "top"),
        ("What is the speed of light in vacuum rounded to km/s?", "299792"),
        ("Which markup language uses tags enclosed in angle brackets to structure web pages?", "HTML"),
        ("What is the currency of Switzerland?", "Swiss franc (CHF)"),
        ("Which TLS version deprecated RSA key transport in favor of ephemeral Diffie-Hellman?", "TLS 1.3"),
    ]

    rag_items = [
        ("What is the Lumora-7 peak luminance, and how long can its battery run before thermal throttling?", "1,450 nits and 2.2 hours before throttling at 41.5 C", ["doc_01", "doc_02"]),
        ("Under continuous streaming on Lumora-7, what is its power draw and the maximum network round-trip allowed to stay under 500 ms total latency?", "680 mW draw and <320 ms network round-trip", ["doc_01", "doc_02"]),
        ("How does NeuroRoute combine dense and sparse retrieval in Qdrant, and what agreement score marks a CRAG chunk as Correct?", "RRF with k=60 on bge-small-en-v1.5 + BM25; CRAG Correct requires >= 0.72", ["doc_03", "doc_04"]),
        ("What happens in the CRAG pipeline when a retrieved chunk from neuroroute_corpus scores 0.58?", "Graded Ambiguous ([0.45, 0.72)), triggering query reformulation or Tier 2/3 escalation", ["doc_03", "doc_04"]),
        ("When does the Solara-9 LFP battery discharge in peak-shaving mode, and what minimum SoC is reserved for the hospital feeder?", "Load > 750 kW between 17:00 and 21:00; 25% minimum SoC", ["doc_05", "doc_06"]),
        ("What triggers Solara-9 islanding, how fast does the static transfer switch isolate, and what is the LFP bank capacity?", "Voltage < 0.88 pu triggers isolation within 12 ms; 2.4 MWh LFP capacity", ["doc_05", "doc_06"]),
        ("How does Cobalt-TX prevent CPU cache false sharing, and how often does it flush dirty descriptors to NVMe WAL?", "64-byte cache-line aligned SPSC ring buffer; flushes every 250 ms", ["doc_07", "doc_08"]),
        ("What is Cobalt-TX's ring buffer slot capacity, and how does it recover frames after power loss?", "8,192 frames; backward replay from latest CRC32C footer", ["doc_07", "doc_08"]),
        ("How does CryoSat-B dump reaction-wheel momentum, and at what frequency/rate does it downlink over Svalbard?", "Cold-gas nitrogen thrusters every 14 orbits; 26.5 GHz Ka-band at 320 Mbps", ["doc_09", "doc_10"]),
        ("What is CryoSat-B's max reaction wheel RPM and how long is each Svalbard downlink pass?", "4,800 RPM and 9-minute passes", ["doc_09", "doc_10"]),
        ("What biomarker thresholds trigger a WardPulse v4 red sepsis alert, and within how many minutes must antimicrobial infusion begin?", "Lactate >= 2.2 mmol/L + qSOFA >= 2 within 60 min; infusion within 45 minutes", ["doc_11", "doc_12"]),
        ("Before starting the 45-minute antibiotic window in WardPulse v4, what specimen step is required after the alert?", "Draw two peripheral blood culture sets", ["doc_11", "doc_12"]),
        ("Which index type cuts IoT sensor footprint by 97%, and after how many days are old partitions archived to Parquet?", "BRIN (pages_per_range=32); partitions > 90 days archived as Zstandard Parquet", ["doc_13", "doc_14"]),
        ("At what row count does the PostgreSQL IoT table adopt daily BRIN partitions, and how are expired partitions removed?", "Exceeding 500 million rows; detached concurrently and archived before drop", ["doc_13", "doc_14"]),
        ("How many extra handshake bytes does Atlas-TLS ML-KEM-768 add in total, and why is 0-RTT disabled on POST requests?", "2,272 bytes (1,184 ClientHello + 1,088 ServerHello); prevents 0-RTT replay attacks", ["doc_15", "doc_16"]),
        ("Which classical curve pairs with ML-KEM-768 in Atlas-TLS, and how long are anti-replay nonces cached in Redis?", "X25519; 120 seconds", ["doc_15", "doc_16"]),
        ("What EC, pH, and water temperature targets keep GreenGrid Tower-C healthy against Pythium root rot?", "EC 1.6-2.0 mS/cm, pH 5.8-6.2, chilled to 19.5 C", ["doc_17", "doc_18"]),
        ("What minimum dissolved oxygen concentration does Tower-C maintain, and what mechanism doses nutrients?", "> 8.0 mg/L DO; dual peristaltic dosing pumps", ["doc_17", "doc_18"]),
        ("How does NeuroRoute configure ONNX Runtime threads on t3.medium, and how does LinUCB normalize query cost?", "intra_op=2, inter_op=1 (ORT_ENABLE_ALL); divides USD spend by $0.005 ceiling", ["doc_19", "doc_20"]),
        ("What CPU latency ceiling does ONNX Runtime target on t3.medium, and what formula governs NeuroRoute's bandit score?", "< 8 ms; Score = lambda * quality_reward - normalized_cost", ["doc_19", "doc_20"]),
        ("Which Caddy directive enables unbuffered SSE streaming from Uvicorn, and what env var points Cloudflare Pages to Caddy?", "flush_interval -1; NEXT_PUBLIC_API_URL", ["doc_21", "doc_22"]),
        ("How does Caddy terminate TLS for NeuroRoute, and which HTTP methods must CORS allow for the static UI?", "TLS 1.3 via Let's Encrypt; GET and POST", ["doc_21", "doc_22"]),
        ("What MetroRail sensor triggers Level-2 depot inspection, and what acoustic threshold flags axle spalling?", "Eddy-current brake pad thickness < 4.5 mm; acoustic kurtosis > 5.8 above 60 km/h", ["doc_23", "doc_24"]),
        ("At what frequency are MetroRail brake pads sampled, and within how many hours must a spalled wheelset be swapped?", "20 Hz; within 72 operating hours", ["doc_23", "doc_24"]),
        ("What reagent mixture extracts 98.4% cobalt and nickel at VoltaCycle, and at what temperature is lithium carbonate precipitated?", "2.0 M sulfuric acid + 4% H2O2 at 65 C; 90 C precipitation", ["doc_25", "doc_26"]),
        ("What purity does VoltaCycle achieve for lithium carbonate, and which compound drives precipitation?", "99.6% purity using sodium carbonate", ["doc_25", "doc_26"]),
        ("What is the Nereus-4 ROV tether length and total optical attenuation at 1550 nm, plus its safety buoyancy margin?", "3,500 m at 0.22 dB/km (0.77 dB total); +14 kg positive buoyancy", ["doc_27", "doc_28"]),
        ("To what depth is Nereus-4 rated, and what material ensures passive ascent if the fiber tether breaks?", "4,000 meters; hollow glass-microsphere syntactic foam", ["doc_27", "doc_28"]),
        ("Where are NeuroRoute OTel GenAI spans persisted, and what two keys must match in the semantic cache alongside TTL?", "SQLite backend/data/traces.db; matching domain category and preset within 86,400 s TTL", ["doc_29", "doc_30"]),
        ("Which OTel attributes track model cost and tokens, and what is the semantic cache retention period?", "gen_ai.request.model, input_tokens, output_tokens, cost_usd; 24 hours (86,400 s)", ["doc_29", "doc_30"]),
        ("How do Lumora-7 waveguide FOV and BLE packet limits constrain wearable audio streaming?", "42-degree diagonal FOV and 18 KB max BLE 5.3 audio frame burst", ["doc_01", "doc_02"]),
        ("How does RRF fusion interact with the CRAG 0.45 Incorrect boundary in NeuroRoute retrieval?", "RRF (k=60) ranks dense/sparse candidates; chunks scoring < 0.45 are graded Incorrect", ["doc_03", "doc_04"]),
        ("If Solara-9 solar is 900 kW and campus load hits 820 kW at 18:30, which reserve constraint still limits discharge?", "Hospital feeder minimum 25% SoC reserve", ["doc_05", "doc_06"]),
        ("How does Cobalt-TX pair lock-free ingestion with NVMe durability?", "8,192-slot cache-aligned SPSC ring buffer flushed every 250 ms to NVMe WAL with CRC32C", ["doc_07", "doc_08"]),
        ("Compare CryoSat-B's orbital momentum management interval with its Svalbard downlink duration.", "Momentum dumped every 14 orbits; downlink passes last 9 minutes at 320 Mbps", ["doc_09", "doc_10"]),
        ("List the clinical timeline from WardPulse qSOFA/lactate detection to antimicrobial administration.", "qSOFA >= 2 + lactate >= 2.2 within 60 min -> draw 2 blood cultures -> infuse within 45 min", ["doc_11", "doc_12"]),
        ("How do BRIN pages_per_range=32 and 90-day Zstandard Parquet archival optimize IoT database storage?", "97% smaller index on active >500M-row partitions and compressed S3 offload after 90 days", ["doc_13", "doc_14"]),
        ("Summarize Atlas-TLS 1.3 post-quantum overhead and replay defense.", "+2,272 B ML-KEM-768 handshake overhead; no 0-RTT on mutating methods + 120 s Redis nonce cache", ["doc_15", "doc_16"]),
        ("How do ONNX thread pinning and LinUCB cost normalization work together in NeuroRoute?", "intra_op=2/inter_op=1 keeps pre-routing <8 ms; bandit scales cost against $0.005 ceiling", ["doc_19", "doc_20"]),
        ("How do Caddy flushing and SQLite span logging preserve low-latency observability?", "Caddy flush_interval -1 streams SSE immediately while OTel spans flush async to traces.db", ["doc_21", "doc_29"]),
    ]

    math_items = [
        ("Solve for x: 3*x + 7 = 28", "7"),
        ("Compute the derivative of f(x) = x**4 - 5*x**2 + 3*x with respect to x", "4*x**3 - 10*x + 3"),
        ("Evaluate the definite integral of 3*x**2 from x=0 to x=4", "64"),
        ("Factor the quadratic expression x**2 - 9*x + 20", "(x - 4)*(x - 5)"),
        ("Compute the determinant of the 2x2 matrix [[4, 7], [2, 6]]", "10"),
        ("Solve the quadratic equation x**2 - 5*x + 6 = 0 for all real roots", "[2, 3]"),
        ("Simplify the algebraic expression (x**2 - 16) / (x - 4)", "x + 4"),
        ("What is the sum of the first 20 positive integers?", "210"),
        ("Compute 17! / 15!", "272"),
        ("Find the remainder when 2**10 is divided by 7", "2"),
        ("Solve the system: 2*x + y = 11 and x - y = 1", "{x: 4, y: 3}"),
        ("Evaluate limit of sin(3*x)/x as x approaches 0", "3"),
        ("Expand (2*x - 3)**3", "8*x**3 - 36*x**2 + 54*x - 27"),
        ("Find the eigenvalues of [[5, 0], [0, -2]]", "{-2: 1, 5: 1}"),
        ("Compute the greatest common divisor of 462 and 1071", "21"),
        ("Compute the least common multiple of 24 and 36", "72"),
        ("Evaluate integrate(exp(-2*x), (x, 0, oo))", "1/2"),
        ("Find the partial fraction decomposition of 1 / (x**2 - 1)", "-1/(2*(x + 1)) + 1/(2*(x - 1))"),
        ("Calculate (3 + 4*I) * (3 - 4*I)", "25"),
        ("Solve log(x, 2) = 5 for x", "32"),
        ("Compute binomial(10, 3)", "120"),
        ("Find the derivative of sin(x) * cos(x) with respect to x", "-sin(x)**2 + cos(x)**2"),
        ("Evaluate sum(k**2, (k, 1, 10))", "385"),
        ("Simplify sqrt(72) + sqrt(18)", "9*sqrt(2)"),
        ("Solve 5*x - 12 <= 18 for x", "x <= 6"),
        ("Compute the dot product of vectors [2, -3, 5] and [4, 1, -2]", "-5"),
        ("Find the roots of x**3 - 6*x**2 + 11*x - 6 = 0", "[1, 2, 3]"),
        ("Evaluate (125**(2/3)) + (16**(3/4))", "33"),
        ("Compute the second derivative of exp(3*x) with respect to x", "9*exp(3*x)"),
        ("Find the inverse of the matrix [[1, 2], [3, 7]]", "[[7, -2], [-3, 1]]"),
        ("Calculate 0.15 * 2400 + 0.08 * 1500", "480"),
        ("If a server handles 450 requests per second, how many requests does it process in 12 minutes?", "324000"),
        ("Compute the variance of the sample dataset [4, 8, 6, 5, 3, 4] (population variance)", "8/3"),
        ("Find the area of a triangle with base 14 cm and height 9 cm", "63"),
        ("Evaluate modular inverse of 3 modulo 11", "4"),
        ("Simplify cos(x)**2 + sin(x)**2 + tan(x)**2", "tan(x)**2 + 1"),
        ("Solve 2**x = 128 for real x", "7"),
        ("Compute the Taylor series of exp(x) around x=0 up to x**3", "1 + x + x**2/2 + x**3/6"),
        ("Find the distance between points (1, 2, 3) and (4, 6, 3)", "5"),
        ("Evaluate factor(x**3 - 8)", "(x - 2)*(x**2 + 2*x + 4)"),
    ]

    multimodal_items = [
        ("Transcribe the attached 16 kHz audio memo and summarize the action items.", "audio/wav", "audio_transcription_summary"),
        ("Analyze the attached DefXV camera frame for pedestrian obstacles and return a concise hazard warning.", "image/png", "vision_hazard_detection"),
        ("Convert the attached voice command MP3 to text and extract the navigation destination.", "audio/mpeg", "audio_intent_extraction"),
        ("Inspect the attached circuit board JPEG for burnt components or lifted solder pads.", "image/jpeg", "vision_pcb_inspection"),
        ("Verify whether the attached chest X-ray PNG shows clear costophrenic angles or pleural effusion risk.", "image/png", "vision_clinical_high_risk"),
        ("Transcribe the field technician WAV clip and extract the reported transformer serial number.", "audio/wav", "audio_field_maintenance"),
        ("Read the handwritten pharmacy dosage label in the attached JPEG and flag any illegible digits.", "image/jpeg", "vision_ocr_high_risk"),
        ("Process the cockpit warning audio MP3 and classify the alarm priority level.", "audio/mpeg", "audio_safety_triage"),
        ("Examine the server rack status LEDs in the attached PNG and identify any amber fault indicators.", "image/png", "vision_datacenter_ops"),
        ("Transcribe the recorded patient intake WAV note and list reported drug allergies.", "audio/wav", "audio_clinical_high_risk"),
        ("Verify if the contract signature block in the attached JPEG matches the stated execution date.", "image/jpeg", "vision_legal_high_risk"),
        ("Transcribe the bilingual emergency dispatch audio clip (MP3) into structured English triage fields.", "audio/mpeg", "audio_emergency_triage"),
        ("Inspect the wind-turbine blade drone photo (PNG) for leading-edge erosion or delamination.", "image/png", "vision_structural_inspection"),
        ("Extract the oscilloscope waveform frequency and peak-to-peak voltage from the attached JPEG.", "image/jpeg", "vision_instrument_readout"),
        ("Transcribe the lab bench WAV recording and extract the pH and molarity measurements.", "audio/wav", "audio_lab_logging"),
        ("Audit the AWS IAM policy screenshot (PNG) for overly permissive wildcard actions.", "image/png", "vision_security_audit"),
        ("Transcribe the substation operator MP3 report and identify the tripped breaker ID.", "audio/mpeg", "audio_grid_incident"),
        ("Check the warehouse pallet barcode JPEG for damaged labels and read the SKU.", "image/jpeg", "vision_logistics_ocr"),
        ("Evaluate the dermatology lesion photo (PNG) using ABCDE visual criteria and recommend specialist review.", "image/png", "vision_clinical_triage"),
        ("Transcribe the DefXV wearable voice query (WAV) asking for nearby transit platform directions.", "audio/wav", "audio_wearable_nav"),
        ("Inspect the brake caliper wear photo (JPEG) and estimate whether pads remain above safe threshold.", "image/jpeg", "vision_automotive_safety"),
        ("Transcribe the quarterly earnings call snippet (MP3) and verify the stated GAAP gross margin.", "audio/mpeg", "audio_financial_audit"),
        ("Identify the traffic sign and speed restriction visible in the attached street-view PNG.", "image/png", "vision_wearable_assist"),
        ("Transcribe the noisy factory floor WAV alert and isolate the machine fault code.", "audio/wav", "audio_industrial_alert"),
        ("Verify the SQL execution plan screenshot (JPEG) and pinpoint the sequential scan bottleneck.", "image/jpeg", "vision_db_diagnostics"),
        ("Transcribe the maritime VHF radio MP3 transmission and extract vessel coordinates.", "audio/mpeg", "audio_maritime_safety"),
        ("Detect PPE compliance (hard hat and high-vis vest) in the construction site PNG.", "image/png", "vision_safety_compliance"),
        ("Transcribe the doctor dictation WAV file and structure the discharge medication schedule.", "audio/wav", "audio_clinical_dictation"),
        ("Analyze the thermal camera JPEG of a switchgear cabinet for hotspots exceeding normal baseline.", "image/jpeg", "vision_thermal_inspection"),
        ("Transcribe the ATC clearance MP3 audio and confirm assigned runway and altimeter setting.", "audio/mpeg", "audio_aviation_compliance"),
        ("Review the smart-glasses HUD mockup PNG for contrast accessibility violations.", "image/png", "vision_ui_audit"),
        ("Transcribe the customer fraud-report WAV voicemail and flag high-risk account takeover cues.", "audio/wav", "audio_fraud_triage"),
        ("Read the analog pressure gauge in the attached JPEG and state whether PSI is in the red zone.", "image/jpeg", "vision_gauge_readout"),
        ("Transcribe the robotics lab MP3 voice log and extract joint torque anomaly timestamps.", "audio/mpeg", "audio_robotics_debug"),
        ("Inspect the surgical tray inventory PNG and confirm all listed instruments are accounted for.", "image/png", "vision_medical_audit"),
        ("Transcribe the air-quality sensor calibration WAV note and extract the CO2 ppm offset.", "audio/wav", "audio_sensor_cal"),
        ("Verify the Kubernetes pod crash-loop terminal screenshot (JPEG) and identify the OOMKilled container.", "image/jpeg", "vision_sre_triage"),
        ("Transcribe the multilingual tour-guide MP3 clip for DefXV real-time captioning.", "audio/mpeg", "audio_wearable_caption"),
        ("Examine the bridge concrete pier PNG for structural spalling or exposed rebar.", "image/png", "vision_civil_inspection"),
        ("Transcribe the emergency nurse handoff WAV memo and highlight critical vital-sign trends.", "audio/wav", "audio_clinical_handoff"),
    ]

    assert len(factual_items) == 40
    assert len(rag_items) == 40
    assert len(math_items) == 40
    assert len(multimodal_items) == 40

    grouped: dict[str, list[dict]] = {
        "factual_qa": [],
        "rag_multihop": [],
        "math_symbolic": [],
        "multimodal_high_risk": [],
    }

    for idx, (q, ans) in enumerate(factual_items, start=1):
        grouped["factual_qa"].append(
            {
                "id": f"factual_{idx:03d}",
                "domain": "factual_qa",
                "query": q,
                "expected_answer": ans,
                "ideal_tier": "tier_1_small",
                "requires_rag": False,
                "requires_math_tool": False,
                "media_mime": None,
            }
        )

    for idx, (q, ans, doc_ids) in enumerate(rag_items, start=1):
        grouped["rag_multihop"].append(
            {
                "id": f"rag_{idx:03d}",
                "domain": "rag_multihop",
                "query": q,
                "expected_answer": ans,
                "supporting_doc_ids": doc_ids,
                "ideal_tier": "tier_2_mid",
                "requires_rag": True,
                "requires_math_tool": False,
                "media_mime": None,
            }
        )

    for idx, (q, ans) in enumerate(math_items, start=1):
        grouped["math_symbolic"].append(
            {
                "id": f"math_{idx:03d}",
                "domain": "math_symbolic",
                "query": q,
                "expected_answer": ans,
                "ideal_tier": "tier_1_small",
                "requires_rag": False,
                "requires_math_tool": True,
                "media_mime": None,
            }
        )

    for idx, (q, mime, task_type) in enumerate(multimodal_items, start=1):
        grouped["multimodal_high_risk"].append(
            {
                "id": f"mm_{idx:03d}",
                "domain": "multimodal_high_risk",
                "query": q,
                "expected_answer": task_type,
                "ideal_tier": "tier_3_frontier" if "high_risk" in task_type or "audit" in task_type else "tier_2_mid",
                "requires_rag": False,
                "requires_math_tool": False,
                "media_mime": mime,
            }
        )

    return grouped


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    cfg = load_config()
    ds = cfg.dataset
    rng = random.Random(ds.seed)

    corpus_docs = build_corpus_documents()
    corpus_ids = {d["doc_id"] for d in corpus_docs}

    grouped = build_all_queries()
    calibration_rows: list[dict] = []
    test_rows: list[dict] = []

    for domain in ds.domains:
        items = list(grouped[domain])
        rng.shuffle(items)
        cal_slice = items[: ds.calibration_per_domain]
        test_slice = items[ds.calibration_per_domain : ds.calibration_per_domain + ds.test_per_domain]
        assert len(cal_slice) == ds.calibration_per_domain
        assert len(test_slice) == ds.test_per_domain
        calibration_rows.extend(cal_slice)
        test_rows.extend(test_slice)

    # Verify strict 40 / 120 split isolation and valid corpus references
    cal_ids = {r["id"] for r in calibration_rows}
    test_ids = {r["id"] for r in test_rows}
    cal_queries = {r["query"] for r in calibration_rows}
    test_queries = {r["query"] for r in test_rows}

    assert len(calibration_rows) == 40, f"Expected 40 calibration rows, got {len(calibration_rows)}"
    assert len(test_rows) == 120, f"Expected 120 test rows, got {len(test_rows)}"
    assert cal_ids.isdisjoint(test_ids), "ID overlap between calibration and test!"
    assert cal_queries.isdisjoint(test_queries), "Query text overlap between calibration and test!"

    for row in calibration_rows + test_rows:
        for doc_id in row.get("supporting_doc_ids", []):
            assert doc_id in corpus_ids, f"Missing corpus doc_id {doc_id}"

    corpus_path = cfg.resolve_path(ds.corpus_path)
    cal_path = cfg.resolve_path(ds.calibration_path)
    test_path = cfg.resolve_path(ds.test_path)

    write_jsonl(corpus_path, corpus_docs)
    write_jsonl(cal_path, calibration_rows)
    write_jsonl(test_path, test_rows)

    print(
        f"Generated corpus={len(corpus_docs)} docs ({corpus_path}), "
        f"calibration={len(calibration_rows)} ({cal_path}), "
        f"test={len(test_rows)} ({test_path}) with seed={ds.seed}."
    )


if __name__ == "__main__":
    main()
