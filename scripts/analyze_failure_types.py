"""Stage 4 failure taxonomy (brief §Stage 4):
  T1 local edit succeeded (in-format reader at the edit site decodes the target) but the output did not change to the target code
  T2 local edit itself failed (edit-site reader does not decode the target) and the output did not change
  T3 edit decodable right after the edit but no longer decodable at a later loop (overwritten) — from the survival subset
  T4 the model cannot do the lookup at all (clean source or clean counterfactual wrong) = 1 − eligible coverage
T1/T2 are computed over clean-eligible runs; T3 over the survival subset (first 100 test worlds, post-norm edit sites)."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
S4 = ROOT / "results/pilot_v1/stage4"
rows, ow = [], []
for f in sorted(S4.glob("runs_*.parquet")):
    d = f.stem.split("_")[1]
    df = pd.read_parquet(f)
    clean = df[df.condition == "clean_original"]
    t4 = 1 - clean.eligible.astype(float).mean()
    e = df[df.site.notna() & df.eligible.astype(bool)].copy()
    e["kind"] = e.condition.where(~e.condition.str.startswith("direct_"), "direct")
    e = e[e.kind.isin(["native", "direct", "full_patch", "stage1_native"]) & ~e.site.str.startswith("it4")]
    e["grp"] = np.where(e.site.str.endswith("post"), "post", "L12")
    s, loc = e.success.astype(bool), e.local_decode_target.astype(bool)
    e["T1_local_ok_output_unchanged"] = loc & ~s
    e["T2_local_fail"] = ~loc & ~s
    e["success_"] = s
    g = e.groupby(["kind", "grp"])[["success_", "T1_local_ok_output_unchanged", "T2_local_fail"]].mean().reset_index()
    g.insert(0, "domain", d); g["T4_model_cannot_lookup"] = t4; g["n_runs"] = e.groupby(["kind", "grp"]).size().values
    rows.append(g)
    # T3 from survival traces
    zf = ROOT / f"cache/stage4/survival_scores_{d}.npz"
    if zf.exists():
        Z = np.load(zf); m = pd.read_parquet(S4 / f"survival_meta_{d}.parquet")
        m["kind"] = m.condition.where(~m.condition.str.startswith("direct_"), "direct")
        for pos in ["qpos", "last"]:
            dec = {k.split("|")[0]: Z[k].argmax(1) == m.target_idx.values for k in Z.files if k.endswith("|" + pos)}
            for (kind, site), mm in m[m.kind.isin(["native", "direct", "full_patch"])].groupby(["kind", "site"]):
                it = int(site[2]); ix = mm.index.values
                later = [f"it{t}_post" for t in range(it + 1, 5)]
                first = dec[site][ix] if pos == "qpos" else dec[later[0]][ix]
                final = dec["it4_post"][ix]
                ow.append(dict(domain=d, kind=kind, edit_site=site, position=pos, n=len(ix),
                               decoded_first=first.mean(), decoded_final=final.mean(),
                               T3_overwritten=(first & ~final).mean(), recovered_later=(~first & final).mean()))
R = pd.concat(rows); R.to_csv(S4 / "failure_taxonomy.csv", index=False)
O = pd.DataFrame(ow); O.to_csv(S4 / "failure_overwrite_survival.csv", index=False)
pd.set_option("display.width", 200)
print((R.set_index(["domain", "kind", "grp"]).drop(columns="n_runs") * 100).round(1).to_string())
print((O.groupby(["domain", "kind", "position"])[["decoded_first", "decoded_final", "T3_overwritten", "recovered_later"]].mean() * 100).round(1).to_string())
