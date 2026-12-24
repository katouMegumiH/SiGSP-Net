# SiGSP-Net

A CPU demonstration of surface-aware protein–ligand pose prediction using [PDB 3PTB](https://doi.org/10.2210/pdb3PTB/pdb), a bovine trypsin–benzamidine complex. The program fits a small network in memory, generates candidate poses, ranks them and reports the heavy-atom root-mean-square deviation (RMSD) in ångströms.

**Scope.** This independent example uses the same complex for fitting and evaluation and takes the pocket center from the crystal ligand. It demonstrates the workflow only. It cannot reproduce the study’s PDBbind results or measure performance on unseen complexes. The original training pipeline, dataset splits and trained checkpoints are outside this release.

## Quick start

The example runs on CPU with Python 3.9, NumPy 1.26.4 and PyTorch 2.4.1. The repository includes the prepared inputs. After installation, you can run it offline without a GPU, a PDBbind account or a model download.

### 1. Download and install

On macOS or Linux, use a terminal with Python 3.9 available as `python3`.

```bash
git clone https://github.com/katouMegumiH/SiGSP-Net.git
cd SiGSP-Net
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, use PowerShell.

```powershell
git clone https://github.com/katouMegumiH/SiGSP-Net.git
cd SiGSP-Net
py -3.9 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If you downloaded the ZIP, extract it and open a terminal in the folder containing `demo.py`. Skip the first two commands in the relevant block.

### 2. Check your installation

```bash
python demo.py --quick
```

The quick run performs two optimizer updates and generates four poses with two reverse steps each. Look for `"n_candidates": 4` and an output directory at the end of the terminal log.

### 3. Run the standard example

```bash
python demo.py
```

The standard run performs 40 optimizer updates and generates 20 poses with 10 reverse steps each. Each run creates a new folder under `outputs/`. Open `summary.json` for the top-ranked pose and `poses.csv` for the full ranking. To choose a destination, run `python demo.py --out my_run` with a new or empty folder.

### 4. Run the tests (optional)

```bash
python -m unittest discover -v
```

The eight tests check the inputs, geometry, ranking and end-to-end execution. A successful run ends with `OK`.

## Read the output

| File | Contents |
| --- | --- |
| `run.json` | Effective configuration, seeds, library versions and input checksums |
| `fit.csv` | Loss components by optimizer update |
| `poses.npz` | Initial and final coordinates in ångströms, scores and zero-based rank-to-candidate indices |
| `poses.csv` | One row per pose in score order, with one-based IDs and symmetry-corrected RMSD |
| `summary.json` | Top-ranked RMSD, lowest RMSD across all poses and bond-length drift |

Read **rank1_RMSD_A** to check the first pose selected by the model. **min_RMSD_A_oracle_only** uses the reference to select the closest pose after scoring. It cannot be used as a Top-1 result. Floating-point results can vary by platform. This example does not run PoseBusters.

## What happens in the example

- `inputs.py` builds local residue, surface and ligand neighborhoods. Pocket features combine residue embeddings, amino-acid groups and centered point coordinates. Averaging coordinates around their own centroid makes that term zero up to rounding. The graph still uses geometric distances and directions.
- `network.py` implements a compact scalar/vector message-passing network with gated cross-graph edges. It predicts translation, rotation and torsional updates and a scalar ranking score.
- `demo.py` initializes the model from scratch. Each update uses three independently perturbed copies of the same reference. The ranking head fits the negative log of one plus the symmetry-corrected RMSD using a smooth L1 loss. No model parameters are loaded from or written to disk.
- Sampling starts from a separately embedded conformer placed around the known center. The example uses a local Euler approximation. Higher scores rank first. Ties favor smaller centroid distance to the known pocket center, then lower candidate ID. The program fixes this order before evaluating generated poses.
- `geometry.py` computes the smallest heavy-atom RMSD over the supplied atom mappings in the receptor coordinate frame, without fitting the ligand to the reference.

### Defaults for this example

See [config.json](config.json) for dimensions, neighborhood cutoffs and noise ranges. The default network uses three layers, width 24 and 12 radial basis functions. Adam uses a learning rate of 0.002, batch size 3 and a gradient norm limit of 5. Each of 20 poses undergoes 10 reverse updates. The seeds are 2026 for initialization and fitting and 2027 for sampling. The quick command overrides only the three counts shown above.

### Input provenance

- [3PTB chain A](https://www.rcsb.org/structure/3PTB) and the [BEN chemical component](https://www.rcsb.org/ligand/BEN) supply the example. The nine heavy atoms follow the order C1, C2, C3, C4, C5, C6, C, N1, N2. The starting conformer was generated from the neutral chemical graph with RDKit ETKDGv3 (seed 314159) and MMFF. Two bond-order-preserving mappings account for ring symmetry.
- `example/3ptb.npz` contains the example geometry, reference, mappings and pocket features. The known center selects 153 residues within 20 Å. A 1.4 Å probe and 128 directions per atom approximate exposed contact points. Farthest-point sampling selects 384 nodes from 4,321 points. This simplified surface omits MSMS triangulation and reentrant regions.
- `example/3ptb_esm.npy` contains 153 × 320 floating-point residue features computed from the 223-residue chain using the last hidden layer of [ESM-2 t6 8M](https://huggingface.co/facebook/esm2_t6_8M_UR50D/tree/c731040fcd8d73dceaa04b0a8e6329b345b0f5df). The encoder weights are excluded. Both bundled arrays load with pickle disabled.
