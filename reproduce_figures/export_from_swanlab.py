#!/usr/bin/env python3
"""Export raw training and validation logs for all paper figures directly from public SwanLab project c7w/D-OPD."""
import csv
import json
import urllib.request
from pathlib import Path

PROJ_ID = "yfdibzuz53hbqh76e23u8"
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Exact SwanLab run registry (every run mapped 1-to-1 to paper figures and tables)
RUNS = {
    # Main JustRL transfer (Fig. 1, Fig. 2, Fig. 4, Fig. 5, Fig. 6, Fig. 9, Table 1a)
    "justrl_qwen3_1p7b_adaptivekl": "xzwu40tcw1by8dpuxpb2o",
    "justrl_qwen3_4b_kl2": "yxetzqhwbukbkg249wkl6",
    "justrl_r1_7b_adaptivekl": "gt2egbaop5s1pan7ifm5c",
    # Main QuestA transfer (Fig. 2, Fig. 5, Fig. 9, Fig. 10, Fig. 11, Table 1b)
    "questa_qwen3_1p7b_kl0p8": "6fxu51wdm9ha5gci8nzlz",
    "questa_r1_7b_kl1p5": "htxcxm38fn9emno1b5o66",
    # Endpoint OPD baseline (Fig. 1a)
    "endpoint_opd_r1_7b_len2k": "9ia4btlu4sujvmgl8w6b9",
    # Small-teacher RL checkpoint transfers into R1-7B (Fig. 3 left & middle)
    "stepteacher_300_r1_7b": "v52bv9gze73fbty1c39xb",
    "stepteacher_600_r1_7b": "3p8zxfdpw3vfkpgn5mbhj",
    "stepteacher_900_r1_7b": "mv4gnskqwxpkti36qholu",
    "stepteacher_1200_r1_7b": "4c6q99p9gvu50lohkwksd",
    "stepteacher_1500_r1_7b": "t6o54n3qicxb3pip26uh1",
    # Nonthinking Qwen3-1.7B RL -> Qwen3-4B Direct-OPD (Fig. 3 right)
    "nonthinking_ckpt100_qwen3_4b_kl1": "6wnjp6oujux1ratz641uz",
    # Sequential composition Stage 2 (Fig. 4)
    "seq_stage2_questa_qwen3_1p7b_kl1": "nf1q591z20thk08q973g9",
    # Length sweep KL=1 (Fig. 7)
    "justrl_qwen3_1p7b_kl1_len512": "in02qlj2v44t6o5r03g24",
    "justrl_qwen3_1p7b_kl1_len2k": "eii3vyog3d1vqy6z4m7zt",
    "justrl_qwen3_1p7b_kl1_len4k": "941xk9h39c5larll1ukaz",
    "justrl_r1_7b_kl1_len512": "5nt02qv2qz4vipeg2j05c",
    "justrl_r1_7b_kl1_len2k": "wfhlwoybvhwoiqazwp0tb",
    "justrl_r1_7b_kl1_len4k": "asrkgg4oqnep5mvepy7gd",
    # KL sweep additional runs (Fig. 9)
    "justrl_r1_7b_kl1p5_len2k_part1": "f6lh8qsm528id17u4kzdn",
    "justrl_r1_7b_kl1p5_len2k_part2": "nj4npo54km1f97hi4ww6i",
    "justrl_r1_7b_kl2_len2k": "nh6htm7njt7qqmu9cnb10",
    "justrl_qwen3_1p7b_kl1p5_len2k": "c9oev1vsznxc3jr9yb4f0",
    "justrl_qwen3_1p7b_kl2_len2k": "wfy9wywn25k41eh0hratd",
    "questa_qwen3_1p7b_kl1_len2k": "bmny8db3fo24ox6hlr6zp",
    "questa_qwen3_1p7b_kl1p5_len2k": "qjrtkidf246lndg87d4wh",
    "questa_qwen3_1p7b_adaptivekl_len2k": "fz7jm1kr5nolyznbg1s4k",
}

def fetch_scalar(requests_list):
    """requests_list: list of (cuid, key). Returns dict[(cuid, key)] -> dict[step -> float]."""
    out = {}
    for i in range(0, len(requests_list), 36):
        batch = requests_list[i:i+36]
        cols = [{"experimentId": cid, "key": k, "rootProId": None, "rootExpId": None} for cid, k in batch]
        req = urllib.request.Request(
            "https://api.swanlab.cn/api/house/metrics/scalar",
            data=json.dumps({"projectId": PROJ_ID, "columns": cols, "xType": "step"}).encode(),
            headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
            method="POST",
        )
        raw = urllib.request.urlopen(req, timeout=30).read().decode().strip()
        if not raw:
            continue
        for item in json.loads(raw):
            cid, k = item["experimentId"], item["key"]
            pts = {int(p["index"]): float(p["data"]) for p in item.get("metrics", []) if p.get("data") is not None}
            out[(cid, k)] = pts
    return out

def write_csv(filename, header, rows):
    path = DATA_DIR / filename
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"Wrote {filename:48s} ({len(rows):4d} rows)")

def main():
    K24 = "val-core/aime24/acc/mean@32"
    K25 = "val-core/aime25/acc/mean@32"
    K24_16 = "val-core/aime24/acc/mean@16"
    KCRIT = "critic/score/mean"
    K_TOV = "val-topk/overlap_ratio"
    K_ROV = "delta_opd/ref_teacher_overlap_ratio"
    K_ENT = ["actor/entropy", "teacher/entropy", "teacher_ref/entropy", "teacher/entropy_minus_ref"]

    reqs = []
    # AIME24/25 for all runs except endpoint_opd (which uses @16)
    for alias, cid in RUNS.items():
        if alias == "endpoint_opd_r1_7b_len2k":
            reqs.append((cid, K24_16))
        else:
            reqs.append((cid, K24))
            reqs.append((cid, K25))

    # Overlap for the 4 main Fig. 5 runs
    for alias in ["justrl_r1_7b_adaptivekl", "justrl_qwen3_1p7b_adaptivekl", "questa_r1_7b_kl1p5", "questa_qwen3_1p7b_kl0p8"]:
        reqs.append((RUNS[alias], K_TOV))
        reqs.append((RUNS[alias], K_ROV))

    # Entropy for the 3 main Fig. 6 & Fig. 10 runs
    for alias in ["justrl_qwen3_1p7b_adaptivekl", "justrl_r1_7b_adaptivekl", "questa_qwen3_1p7b_kl0p8"]:
        for k in K_ENT:
            reqs.append((RUNS[alias], k))

    # Critic dense token reward for all 13 KL sweep run segments (Fig. 9)
    kl_aliases = [
        "justrl_r1_7b_kl1_len2k", "justrl_r1_7b_kl1p5_len2k_part1", "justrl_r1_7b_kl1p5_len2k_part2",
        "justrl_r1_7b_kl2_len2k", "justrl_r1_7b_adaptivekl",
        "justrl_qwen3_1p7b_kl1_len2k", "justrl_qwen3_1p7b_kl1p5_len2k",
        "justrl_qwen3_1p7b_kl2_len2k", "justrl_qwen3_1p7b_adaptivekl",
        "questa_qwen3_1p7b_kl0p8", "questa_qwen3_1p7b_kl1_len2k",
        "questa_qwen3_1p7b_kl1p5_len2k", "questa_qwen3_1p7b_adaptivekl_len2k",
    ]
    for alias in kl_aliases:
        reqs.append((RUNS[alias], KCRIT))

    reqs = sorted(set(reqs))
    print(f"Fetching {len(reqs)} (run, metric) series from SwanLab...")
    m = fetch_scalar(reqs)

    # 1. Endpoint OPD (Fig. 1a)
    ep = m.get((RUNS["endpoint_opd_r1_7b_len2k"], K24_16), {})
    # 9ia4btlu4sujvmgl8w6b9 ran with val_before_train=False (first logged eval at step 20).
    # Both Direct-OPD and vanilla OPD start from the same R1-Distill-7B checkpoint,
    # so step 0 uses the shared initial R1-Distill-7B score from gt2egbaop5s1pan7ifm5c.
    r1_s0 = m[(RUNS["justrl_r1_7b_adaptivekl"], K24)][0]
    ep_rows = [[0, f"{r1_s0:.6f}"]] + [[s, f"{ep[s]:.6f}"] for s in sorted(ep) if 20 <= s <= 300]
    write_csv("fig1_endpoint_opd_r1_7b_aime24.csv", ["step", "aime24_acc"], ep_rows)

    # 2. Main transfer AIME24/25 curves (Figs 1, 2, 4, 11)
    def export_aime(alias, out_name, prepend_s0=None):
        cid = RUNS[alias]
        a24 = m.get((cid, K24), {})
        a25 = m.get((cid, K25), {})
        steps = sorted(set(a24) | set(a25))
        rows = []
        if prepend_s0 and 0 not in steps:
            rows.append([0, f"{prepend_s0[0]:.6f}", f"{prepend_s0[1]:.6f}"])
        for s in steps:
            rows.append([s, f"{a24[s]:.6f}" if s in a24 else "", f"{a25[s]:.6f}" if s in a25 else ""])
        write_csv(out_name, ["step", "aime24_acc_mean32", "aime25_acc_mean32"], rows)

    export_aime("justrl_r1_7b_adaptivekl", "main_justrl_r1_7b_aime.csv")
    export_aime("justrl_qwen3_1p7b_adaptivekl", "main_justrl_qwen3_1p7b_aime.csv")
    # yxetzqhwbukbkg249wkl6 ran with val_before_train=False (first logged eval at step 20);
    # prepend the pre-evaluated base Qwen3-4B AIME24/25 scores (0.725, 0.656) reported in Table 1.
    export_aime("justrl_qwen3_4b_kl2", "main_justrl_qwen3_4b_aime.csv", prepend_s0=(0.725, 0.656))
    export_aime("questa_r1_7b_kl1p5", "main_questa_r1_7b_aime.csv")
    export_aime("questa_qwen3_1p7b_kl0p8", "main_questa_qwen3_1p7b_aime.csv")
    export_aime("seq_stage2_questa_qwen3_1p7b_kl1", "fig4_seq_stage2_questa_qwen3_1p7b_aime.csv")

    # 3. Fig. 3: StepTeacher T300..T1500 & Nonthinking Qwen3-4B
    st_rows = []
    for t in [300, 600, 900, 1200, 1500]:
        cid = RUNS[f"stepteacher_{t}_r1_7b"]
        a24 = m.get((cid, K24), {})
        a25 = m.get((cid, K25), {})
        for s in sorted(set(a24) | set(a25)):
            st_rows.append([f"T{t}", s, f"{a24[s]:.6f}" if s in a24 else "", f"{a25[s]:.6f}" if s in a25 else ""])
    write_csv("fig3_stepteacher_r1_7b_aime.csv", ["teacher_checkpoint", "step", "aime24_acc_mean32", "aime25_acc_mean32"], st_rows)
    export_aime("nonthinking_ckpt100_qwen3_4b_kl1", "fig3_nonthinking_qwen3_4b_aime.csv")

    # 4. Fig. 5: Overlap ratios (full 300 raw steps, aligned with main runs!)
    for pair_name, r1_alias, q_alias in [
        ("fig5_justrl_overlap_raw.csv", "justrl_r1_7b_adaptivekl", "justrl_qwen3_1p7b_adaptivekl"),
        ("fig5_questa_overlap_raw.csv", "questa_r1_7b_kl1p5", "questa_qwen3_1p7b_kl0p8"),
    ]:
        r1_t = m[(RUNS[r1_alias], K_TOV)]
        r1_r = m[(RUNS[r1_alias], K_ROV)]
        q_t = m[(RUNS[q_alias], K_TOV)]
        q_r = m[(RUNS[q_alias], K_ROV)]
        steps = sorted(set(r1_t) & set(r1_r) & set(q_t) & set(q_r))
        rows = [[s, f"{r1_t[s]:.6f}", f"{r1_r[s]:.6f}", f"{q_t[s]:.6f}", f"{q_r[s]:.6f}"] for s in steps]
        write_csv(pair_name, ["step", "r1_7b_teacher_overlap", "r1_7b_ref_overlap", "qwen3_1p7b_teacher_overlap", "qwen3_1p7b_ref_overlap"], rows)

    # 5. Fig. 6 & Fig. 10: Entropy diagnostics (full 300-step SwanLab logs from main runs)
    for alias, fname in [
        ("justrl_qwen3_1p7b_adaptivekl", "fig6_justrl_qwen3_1p7b_entropy_raw.csv"),
        ("justrl_r1_7b_adaptivekl", "fig6_justrl_r1_7b_entropy_raw.csv"),
        ("questa_qwen3_1p7b_kl0p8", "fig10_questa_qwen3_1p7b_entropy_raw.csv"),
    ]:
        cid = RUNS[alias]
        ks = [m[(cid, k)] for k in K_ENT]
        steps = sorted(set(ks[0]) & set(ks[1]) & set(ks[2]) & set(ks[3]))
        rows = [[s] + [f"{ks[j][s]:.6f}" for j in range(4)] for s in steps]
        write_csv(fname, ["step", "actor_entropy", "teacher_entropy", "teacher_ref_entropy", "teacher_entropy_minus_ref"], rows)

    # 6. Fig. 7: Length sweep (KL=1, 512 / 2k / 4k)
    for student, a512, a2k, a4k, fname in [
        ("qwen3_1p7b", "justrl_qwen3_1p7b_kl1_len512", "justrl_qwen3_1p7b_kl1_len2k", "justrl_qwen3_1p7b_kl1_len4k", "fig7_length_sweep_qwen3_1p7b.csv"),
        ("r1_7b", "justrl_r1_7b_kl1_len512", "justrl_r1_7b_kl1_len2k", "justrl_r1_7b_kl1_len4k", "fig7_length_sweep_r1_7b.csv"),
    ]:
        def avg_map(al):
            c = RUNS[al]
            return {s: 0.5*(m[(c, K24)][s] + m[(c, K25)][s]) for s in set(m[(c, K24)]) & set(m[(c, K25)])}
        d512, d2k, d4k = avg_map(a512), avg_map(a2k), avg_map(a4k)
        steps = sorted(set(d512) | set(d2k) | set(d4k))
        rows = [[s, f"{d512[s]:.6f}" if s in d512 else "", f"{d2k[s]:.6f}" if s in d2k else "", f"{d4k[s]:.6f}" if s in d4k else ""] for s in steps]
        write_csv(fname, ["step", "len512_aime_avg", "len2k_aime_avg", "len4k_aime_avg"], rows)

    # 7. Fig. 9: KL sweep (AIME avg + full 300-step critic/score/mean)
    # Note: JustRL -> R1-7B KL=1.5 was resumed from checkpoint 20 (part2), so part2
    # supersedes part1 on overlapping steps 21..28.
    def merged_metric(aliases, k):
        out_d = {}
        for al in aliases:
            out_d.update(m.get((RUNS[al], k), {}))
        return out_d

    kl_groups = [
        ("fig9_kl_sweep_r1_7b", [
            ("kl1", ["justrl_r1_7b_kl1_len2k"]),
            ("kl1p5", ["justrl_r1_7b_kl1p5_len2k_part1", "justrl_r1_7b_kl1p5_len2k_part2"]),
            ("kl2", ["justrl_r1_7b_kl2_len2k"]),
            ("adaptive", ["justrl_r1_7b_adaptivekl"]),
        ]),
        ("fig9_kl_sweep_qwen3_1p7b", [
            ("kl1", ["justrl_qwen3_1p7b_kl1_len2k"]),
            ("kl1p5", ["justrl_qwen3_1p7b_kl1p5_len2k"]),
            ("kl2", ["justrl_qwen3_1p7b_kl2_len2k"]),
            ("adaptive", ["justrl_qwen3_1p7b_adaptivekl"]),
        ]),
        ("fig9_kl_sweep_questa_qwen3_1p7b", [
            ("kl0p8", ["questa_qwen3_1p7b_kl0p8"]),
            ("kl1", ["questa_qwen3_1p7b_kl1_len2k"]),
            ("kl1p5", ["questa_qwen3_1p7b_kl1p5_len2k"]),
            ("adaptive", ["questa_qwen3_1p7b_adaptivekl_len2k"]),
        ]),
    ]
    for prefix, cols_spec in kl_groups:
        # AIME avg
        avgs = {}
        for cname, als in cols_spec:
            d24 = merged_metric(als, K24)
            d25 = merged_metric(als, K25)
            avgs[cname] = {s: 0.5*(d24[s] + d25[s]) for s in set(d24) & set(d25)}
        steps = sorted(set().union(*[set(d) for d in avgs.values()]))
        rows = [[s] + [f"{avgs[cn][s]:.6f}" if s in avgs[cn] else "" for cn, _ in cols_spec] for s in steps]
        write_csv(f"{prefix}_aime_avg.csv", ["step"] + [cn for cn, _ in cols_spec], rows)
        # Critic dense token reward (300 steps!)
        crits = {cn: merged_metric(als, KCRIT) for cn, als in cols_spec}
        csteps = sorted(set().union(*[set(d) for d in crits.values()]))
        crows = [[s] + [f"{crits[cn][s]:.6f}" if s in crits[cn] else "" for cn, _ in cols_spec] for s in csteps]
        write_csv(f"{prefix}_critic_raw.csv", ["step"] + [cn for cn, _ in cols_spec], crows)

    # Save run registry JSON for provenance
    (DATA_DIR / "swanlab_run_registry.json").write_text(json.dumps({
        "project": "c7w/D-OPD",
        "project_url": "https://swanlab.cn/@c7w/D-OPD/v0/overview",
        "runs": {k: {"cuid": v, "url": f"https://swanlab.cn/@c7w/D-OPD/runs/{v}/chart"} for k, v in RUNS.items()}
    }, indent=2))
    print("Done exporting all raw SwanLab data!")

if __name__ == "__main__":
    main()
