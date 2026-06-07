# Using `scpack` as `mpnn.packing` inside Foundry

`scpack` is written to be **location-independent**:
- internal imports are relative (`.base`, `...base`) → independent of the package name;
- Foundry deps are absolute (`from mpnn.inference_engines...`) → resolved via `PYTHONPATH`.

So it runs unchanged whether you import it as `scpack` (standalone, on `PYTHONPATH`) or expose
it as `mpnn.packing` inside a Foundry checkout. Two ways to do the latter:

## Option A — symlink (recommended for development; repo stays the source of truth)

```bash
source ../env.sh        # sets $REPO and $FOUNDRY
ln -s "$REPO/src/scpack" "$FOUNDRY/models/mpnn/src/mpnn/packing"
# now both `import scpack` and `import mpnn.packing` work and point to the same files
```
or run `./link_into_foundry.sh`. Remove with `rm "$FOUNDRY/models/mpnn/src/mpnn/packing"`.

Caveat: a symlinked package is fine for local use but is not what you would commit. Note that
`.cif`/`.pt` outputs are gitignored, and the symlink itself should not be committed into Foundry.

## Option B — copy + vendor (for an actual Foundry PR)

```bash
cp -r "$REPO/src/scpack" "$FOUNDRY/models/mpnn/src/mpnn/packing"
```
No import edits are needed (see above). For upstreaming, the main review concern is the
vendored OpenFold subset under `models/ligandmpnn_sc/_vendor/openfold/` (Apache-2.0) — it
inflates the diff. Options to discuss with maintainers: depend on an OpenFold package, port the
~5 needed tables/functions into AtomWorks, or keep the isolated subset with its license intact.

## Wiring into MPNN inference

`scpack.inference.design_and_pack(...)` already runs packing as a post-step over
`MPNNInferenceEngine` (it captures the tokenized `network_input` + `S_sampled` by wrapping
`model.forward`, without modifying the engine). A tighter integration would add an optional
packing step to the engine itself and emit the packed CIF alongside the design outputs.
