"""E6: measured SRAM-PUF reserve (84 STM32L152 boards): entropy, reliability, unlock budget."""

import numpy as np
from common import save

from keytide.postproc import CodeOffset
from keytide.puf import REGION, _enrol, debiased_profile, load_sram, reserve_design, screen_devices

if __name__ == "__main__":
    bits = load_sram()
    hd, ok = screen_devices(bits)
    prof = debiased_profile(bits)
    designs = {b: reserve_design(prof["ber_worst"], prof["h_min"], blocks=b) for b in (1, 2, 4, 8)}
    d = designs[4]
    unlocks = [n // d["cells"] for n in prof["bits"]]
    # a conventional design that trusts rho = 0.95 on raw cells, evaluated on the same silicon
    naive_t = next(x for x in (reserve_design(prof["raw_ber"], 0.95, blocks=4),) if x)
    naive_true = 4 * (prof["raw_h_min"] * 1023 - (1023 - naive_t["k"]))
    # bit-true reproduction on the later weeks of every accepted board
    rng = np.random.default_rng(6)
    code = CodeOffset(d["n"], d["k"])
    w = bits[ok][:, :, REGION]
    ref, stable = _enrol(w, 5)
    a = np.flatnonzero((np.arange(w.shape[2]) // 64) % 2 == 0)
    a = a[a + 64 < w.shape[2]]
    words, tests = [], []
    for i in range(len(w)):
        keep = a[stable[i, a] & stable[i, a + 64] & (ref[i, a] != ref[i, a + 64])][: 2 * 1023]
        words.append(np.repeat(ref[i, keep].reshape(2, 1023).astype(np.uint8), 4, 0))
        tests.append(w[i, 5:][:, keep].reshape(4, 2, 1023).transpose(1, 0, 2).reshape(8, 1023).astype(np.uint8))
    words, tests = np.concatenate(words), np.concatenate(tests)
    pick = rng.permutation(len(words))[:240]
    helper = code.sketch(words[pick], rng)
    rec, good = code.recover(tests[pick], helper)
    exact = (rec == words[pick]).all(1)
    save(
        "e6_puf",
        dict(
            profile=prof,
            template_hd=hd.tolist(),
            accepted=ok.tolist(),
            designs=designs,
            unlocks=unlocks,
            naive=dict(design=naive_t, true_bits=naive_true),
            decode=dict(words=len(pick), failures=int((~exact).sum()), max_errors=int((tests != words).sum(1).max())),
        ),
    )
    print({k: v for k, v in prof.items() if not isinstance(v, list)})
    print("designs", designs)
    print("unlocks min/median/max", min(unlocks), np.median(unlocks), max(unlocks))
    print(
        "naive claims",
        naive_t["ell"],
        "true",
        round(naive_true),
        "| decode failures",
        int((~exact).sum()),
        "/",
        len(pick),
        "max errors in 1023:",
        int((tests != words).sum(1).max()),
        "t =",
        d["t"],
    )
