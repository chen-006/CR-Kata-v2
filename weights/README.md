# weights/

Small metadata lives in git; the binaries are attached to the
[v1.0.0 release](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.0.0).

| file | in git | size | SHA-256 |
|---|:---:|---:|---|
| `actor_u008100.json` | yes | 1 KB | manifest, pins every digest below |
| `RESULTS_u8100.json` | yes | 6 KB | Wave-3 128-game evaluation record |
| `actor_u008100.npz` | release | 75.3 MiB | `f6cdb92923ff4c8d8013bd33b068d7bab02b3f059f8dff25cedc08b87f3b539e` |
| `static_tab_v4.npy` | release | 512 KiB | `c98bb7b8eebee99e1c7691fd7db63c490035fd8eb1d655ba9a81b118f658848b` |
| `card_desc_v4.npy` | release | 48.5 KiB | `26935ca71c60366aa4ea5006f60ead63a61a09ca7c715281bc5e5994d16082a5` |

Download into this folder:

```sh
gh release download v1.0.0 -R chen-006/CR-Kata-v2 -D weights \
   -p actor_u008100.npz -p static_tab_v4.npy -p card_desc_v4.npy
```

or with curl:

```sh
for f in actor_u008100.npz static_tab_v4.npy card_desc_v4.npy; do
  curl -L -o weights/$f https://github.com/chen-006/CR-Kata-v2/releases/download/v1.0.0/$f
done
```

Then check them with `python -I -B runtime/apex18m_torch.py --self-test --device cpu`, which
verifies the NPZ hash, the actor digest and the table digests in `actor_u008100.json` (table
digests are computed over the little-endian row-major array bytes, without the NPY header).

Format: `cr_clean_7way_v1`, profile `apex_18m_7way`, 19,590,225 parameters, Schema 4.2,
`ghost_horizon=60`, `ghost_idle_mode=1`, `cap_tile=10.0`, default evaluation temperatures
`(1.0, 0.5, 0.5)`.
