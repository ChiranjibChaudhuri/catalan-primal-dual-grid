# Prospective exact snapshot clarification

2026-10-30, after untimed baseline1 correctness and before any timed runs.
All primary default queries replay the copied exact default-configuration.json,
configuration ID 5d5eddf278cd77f8b4a7a3465bc7861328b1790d28e8b1fc89db88f2f2219278.
The earlier baseline1 correctness used the procedural default with this same ID;
its output checksum 2df0a58f...6513a3 is an output digest, not another grid ID.
Separate cold procedural recipe construction, JSON snapshot parse, and validated
snapshot replay from pre-parsed JSON. The primary snapshot bytes are compiled
into the benchmark binary; disk and process startup are excluded. The explicit
A3 control retains its documented procedural recipe. Comparison timing labels
must retain their source manifest and binary digest.
