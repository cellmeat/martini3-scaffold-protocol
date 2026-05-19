# Martini 3 CG-MD Protocol Plan — Protein + Polysaccharide Scaffolds on Tufts HPC

> **Status:** planning document. No `.mdp` files, scripts, or SLURM templates have been written yet. This document is the design that will drive implementation. Open decisions in §7 must be resolved before code is generated.

> **Target system:** Protein + polysaccharide scaffolds (cellulose, chitosan, alginate first; broader compatibility table below).
> **Force field:** Martini 3 (Souza et al., *Nat. Methods* 2021).
> **Execution:** CUDA-enabled GROMACS on the Tufts HPC cluster, SLURM submission.
> **Scientific context:** Dylan's PhD ORP — CG-MD scaffolds bridge to wet-lab rheology / texture-profile analysis (TPA) via observables defined in §6.

---

## Pipeline overview

```mermaid
flowchart TD
    %% Inputs
    PDB[Protein source<br/>PDB or AlphaFold]
    POLY[Polysaccharide<br/>see compatibility table]

    %% Stage 1: Prep
    PDB --> PREP1[Stage 1a: Protein prep<br/>pdb2pqr / PROPKA / DSSP]
    POLY --> CHK{Martini 3<br/>topology<br/>validated?}
    CHK -->|Yes| POLY_OK[Stage 1b: polyply<br/>gen_params + gen_coords]
    CHK -->|No / partial| POLY_HAND[Stage 1b': Hand-parameterize<br/>+ atomistic validation]
    POLY_HAND --> POLY_OK

    %% Stage 2: CG mapping
    PREP1 --> DECEN{Large<br/>conformational<br/>change expected?}
    DECEN -->|No| ELN[Stage 2: martinize2 -elastic<br/>ElNeDyn k=700 kJ/mol/nm2<br/>el=0.5 eu=0.9]
    DECEN -->|Yes| GOM[Stage 2: martinize2 -go<br/>Go-Martini 3 + contact map]
    ELN --> CGPROT[CG protein topology + coords]
    GOM --> CGPROT

    %% Stage 3-4: Assembly
    CGPROT --> ASM[Stage 3: gmx insert-molecules<br/>+ gmx solvate W water<br/>polarizable if highly charged]
    POLY_OK --> ASM
    ASM --> ION[Stage 4: gmx genion<br/>0.15 M NaCl<br/>SQ5 Na+ if charged sugars]

    %% Stage 5-8: Simulation
    ION --> EM[Stage 5: EM<br/>steep emtol=100<br/>then optional cg]
    EM --> NVT[Stage 6: NVT<br/>dt=5 fs, 1 ns<br/>v-rescale 310 K<br/>backbone + ring restraints]
    NVT --> NPT1[Stage 7a: NPT Berendsen<br/>500 ps, dt=10 fs<br/>volume relax only]
    NPT1 --> NPT2[Stage 7b: NPT c-rescale<br/>5 ns, dt=20 fs<br/>correct ensemble]
    NPT2 --> PROD[Stage 8: Production<br/>dt=20 fs, 1 us+ per replica<br/>SLURM GPU on Tufts<br/>-update gpu -bonded gpu]

    %% Stage 9: Analysis
    PROD --> A1[RMSD / RMSF<br/>Rg / end-to-end]
    PROD --> A2[Persistence length<br/>WLC fit]
    PROD --> A3[Green-Kubo<br/>G of t, eta_0]
    PROD --> A4[Network connectivity<br/>percolation]

    A1 --> RHEO[Rheology / TPA bridge<br/>G', G'', eta_0<br/>hardness, springiness]
    A2 --> RHEO
    A3 --> RHEO
    A4 --> RHEO

    %% Styling
    classDef decision fill:#fff3cd,stroke:#856404,color:#000
    classDef analysis fill:#d4edda,stroke:#155724,color:#000
    classDef sim fill:#cce5ff,stroke:#004085,color:#000
    classDef io fill:#e2e3e5,stroke:#383d41,color:#000

    class CHK,DECEN decision
    class A1,A2,A3,A4 analysis
    class EM,NVT,NPT1,NPT2,PROD sim
    class PDB,POLY,RHEO io
```

---

## 1. Repo Layout (planned)

```
/home/dylan/cg_md_protocol/
├── README.md                                # already exists; will be expanded
├── protocol.md                              # top-level human-readable protocol narrative w/ citations
├── docs/
│   ├── PROTOCOL_PLAN.md                     # this file
│   ├── stage_validation.md                  # sanity-check criteria per stage (see §5)
│   └── rheology_bridge.md                   # how CG observables map to wet-lab rheology/TPA (see §6)
├── env/
│   ├── tufts_modules.md                     # documented module-load incantations + how to verify them
│   └── conda_environment.yml                # martinize2 / polyply / mdanalysis env (CPU side; GROMACS itself comes from module)
├── mdp/
│   ├── em_steep.mdp                         # energy minimization, steepest descent
│   ├── em_cg.mdp                            # optional second-stage minimization, conjugate gradient
│   ├── nvt_posres.mdp                       # NVT eq w/ position restraints on protein backbone + saccharide ring beads
│   ├── npt_berendsen.mdp                    # short NPT eq w/ Berendsen barostat (volume relax only)
│   ├── npt_crescale.mdp                     # longer NPT eq w/ c-rescale (correct ensemble fluctuations)
│   └── prod.mdp                             # production MD
├── topology/
│   ├── martini_3.0.0/                       # symlink / copy of force-field directory (martini_v3.0.0.itp + ions + water + carbohydrate .itp)
│   └── README.md                            # which Martini 3 release commit is pinned and where it was downloaded from
├── scripts/
│   ├── 01_prep_atomistic.sh                 # download/clean PDB or AlphaFold model; protonate; check missing residues
│   ├── 02_martinize_protein.sh              # martinize2 invocation w/ -dssp -elastic OR -go
│   ├── 03_build_polysaccharide.sh           # polyply gen_params + gen_coords
│   ├── 04_assemble_system.sh                # gmx insert-molecules / gmx solvate / gmx genion
│   ├── 05_run_local_quicktest.sh            # 10k-step sanity check (NOT for HPC)
│   └── analysis/
│       ├── rmsd_rmsf.py                     # MDAnalysis-based
│       ├── rg_end_to_end.py
│       ├── contact_map.py                   # protein-saccharide contact frequencies
│       ├── persistence_length.py            # worm-like-chain fit; rheology bridge
│       ├── stress_autocorr.py               # Green-Kubo viscosity / shear modulus from off-diagonal pressure tensor
│       └── network_connectivity.py          # graph analysis of saccharide-saccharide H-bonds → gel network metric
├── slurm/
│   ├── run_gpu.sh                           # the heavily-annotated submission script
│   ├── run_array_replicas.sh                # SLURM array template for replica ensembles
│   └── README.md                            # Tufts-specific notes + verification commands
├── references/
│   ├── polysaccharide_compatibility.md      # the master table (see §3)
│   ├── citations.bib                        # all primary literature in BibTeX
│   └── decisions.md                         # log of "why we chose X over Y" with citation hooks
└── systems/
    └── README.md                            # placeholder; each scaffold system gets a subdir (input PDBs, sequences, configs)
```

Rationale: separates *parameters* (`mdp/`), *executables* (`scripts/`, `slurm/`), *force-field assets* (`topology/`), *literature* (`references/`), and *per-system inputs* (`systems/`). This is the same separation used in the Marrink-lab tutorial conventions.

---

## 2. Per-Stage Parameter Plan (with citations bound to decisions)

### Stage 0: Force-field version pinning

- **Decision:** Use the latest stable Martini 3 protein/ion/water release (`martini_v3.0.0.itp` + corresponding ions and solvent) plus the **Martini 3 Lipidome 2025 update** for any lipid additions, plus carbohydrate `.itp`s from the Grünewald 2022 carbohydrate paper (and per-polysaccharide papers — see §3).
- **Why:** Souza et al., *Nat. Methods* 2021 (https://www.nature.com/articles/s41592-021-01098-3) is the foundational reparameterization. The Pedersen 2025 lipidome update (https://pubs.acs.org/doi/10.1021/acscentsci.5c00755) supersedes earlier Martini 3 lipid parameters and we should use the post-update files even if no lipids are present this version (consistency).
- **Action:** `topology/README.md` will record the exact git commit / DOI version pulled.

### Stage 1: Atomistic structure prep

- Protein: from PDB (preferred) or AlphaFold model. Clean with `pdb2pqr` or `pdbfixer`, assign protonation at pH 7.0 (or user-specified) with PROPKA. Run DSSP to get secondary structure assignment ahead of martinize2.
- Polysaccharide: build atomistic reference oligomer for short chains (DoP ≤ 20) only if validation against atomistic data is needed; for production CG, structure is built directly from polyply (skip atomistic build entirely for long chains).
- **Citation hook:** atomistic prep is non-controversial; the only literature-grounded choice is that for **chitosan**, the deacetylation pattern and protonation state matter and must be specified explicitly before mapping — Salinas-Pena et al. 2025 (https://pubs.acs.org/doi/10.1021/acs.biomac.5c00683) provides tunable acetylation per residue.

### Stage 2: Coarse-graining

**Protein — martinize2:**

- Base command planned (justification per flag):
  - `-ff martini3001` → Martini 3.0.0.1 protein force field (Souza 2021; Kroon 2023 codifies this naming).
  - `-dssp` → use DSSP-assigned secondary structure to assign backbone bonded terms (Kroon et al., *eLife* 2023, https://elifesciences.org/articles/90627 — vermouth-based mapping).
  - `-p backbone` → write position restraints on backbone beads, used during NVT/NPT (standard Martini practice).
  - **Structural bias choice — two options planned, user picks per system:**
    - **(A) ElNeDyn elastic network** (default): `-elastic -ef 700 -el 0.5 -eu 0.9`. Force constant 700 kJ/mol/nm², lower cutoff 0.5 nm, upper cutoff 0.9 nm. Justified by Periole et al. 2009 ElNeDyn paper and reproduced in Martini 3 tutorials (https://cgmartini.nl/docs/tutorials/Martini3/ProteinsI/Tut1.html) which uses `-el 0 -eu 0.85`. We bump lower to 0.5 nm to skip i,i+1 bonds (avoid double-counting backbone bonded terms).
    - **(B) Gō-Martini 3** if the user wants conformational changes (e.g., binding-induced reorganization): `-go contact_map.out -go-low 0.3 -go-up 1.1 -go-eps 9.414`. Contact map generated via http://pomalab.ippt.pan.pl/GoContactMap/ (rCSU+OV criterion). Justified by Souza et al. 2024 GōMartini 3 (https://www.biorxiv.org/content/10.1101/2024.04.15.589479) and the optimized contact map paper from 2025 (https://www.biorxiv.org/content/10.1101/2025.11.14.688437).
- **Decision rule documented in `references/decisions.md`:** "Use ElNeDyn unless the protein is expected to undergo a large domain motion or ligand-induced conformational change, in which case use Gō-Martini 3."

**Polysaccharide — polyply:**

- `polyply gen_params -lib martini3 -seq <RES>:<N> -name <NAME> -o chain.itp` then `polyply gen_coords -p chain.itp -name <NAME> -o chain.gro -box <X Y Z>`.
- Library availability per polysaccharide is the main risk (see §3).
- Branched polysaccharides (dextran, glycogen, amylopectin) require explicit branch definitions via `gen_seq` or hand-written sequence files; this is harder.
- **Citation hook:** Grünewald et al., *Nat. Commun.* 2022 (https://www.nature.com/articles/s41467-021-27627-4) is the canonical polyply citation. The carbohydrate parameters for monosaccharide bead choices come from Grünewald et al., *JCTC* 2022 (https://pubs.acs.org/doi/10.1021/acs.jctc.2c00757).

### Stage 3: System assembly + solvation

- Tool: **`gmx insert-molecules`** for placing protein then polysaccharide chains at non-overlapping positions, then **`gmx solvate -cs water-eq.gro`** with Martini 3 standard water (W bead).
- **No `insane`** unless a lipid bilayer is added later; insane is membrane-focused (Wassenaar et al., *JCTC* 2015, https://pubs.acs.org/doi/10.1021/acs.jctc.5b00209). Plan to mention insane in `protocol.md` as the tool of choice if/when the user adds a membrane scaffold.
- **Solvent choice:** standard W water for protein+polysaccharide-in-water. Plan to add a flag in `protocol.md` for the user to switch to **polarizable Martini 3 water** (Pedersen 2024 https://www.sciencedirect.com/science/article/abs/pii/S0927775724024002, building on Yesylevskyy 2010 https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1000810) if highly charged polysaccharides (alginate, heparin, chondroitin sulfate) cause over-aggregation — the chondroitin sulfate paper explicitly warns about this (https://www.biorxiv.org/content/10.1101/2025.10.20.683363).
- **Antifreeze water (WF beads):** required only if simulations are run near or below 280 K. For 310 K production this is unnecessary (Marrink et al. *JPCB* 2007 origin paper). Mark this in the protocol as "not used by default; add ~10% WF if T < 290 K."

### Stage 4: Ion neutralization + physiological salt

- `gmx genion` to add NaCl to **0.15 M** plus enough counter-ions to neutralize charged saccharides (alginate carboxylates, chondroitin sulfates, chitosan amines, etc.).
- **Critical:** Martini 3 default Na+/Cl- are TQ5 (tiny) beads. Fábián, Thallmair, Hummer 2022 (https://pubs.aip.org/aip/jcp/article/157/3/034101/2841482) showed these limit dt to ~25 fs and recommend either (a) heavier ion mass or (b) larger ion bead (SQ5). For polysaccharide systems with substantial charge, **plan to use SQ5-sized Na+** and document this in `references/decisions.md`. This is a literature-grounded deviation from the unmodified Martini 3 ions distribution.

### Stage 5: Energy minimization (`mdp/em_steep.mdp` and optionally `mdp/em_cg.mdp`)

Planned parameters:

- `integrator = steep`
- `nsteps = 50000`, `emtol = 100` (kJ/mol/nm) for steep; if needed `integrator = cg`, `emtol = 10` for a second pass.
- `nstlist = 10`, `cutoff-scheme = Verlet`
- `coulombtype = reaction-field`, `rcoulomb = 1.1`, `epsilon_r = 15`, `epsilon_rf = 0`
- `vdw-type = cutoff`, `vdw-modifier = Potential-shift-verlet`, `rvdw = 1.1`
- `constraints = none` (CG minimization with constraints can stall)
- Justification: standard Martini 3 nonbonded settings (de Jong et al. *JCTC* 2016 cut-off conventions, reaffirmed in Souza 2021 SI; epsilon_r = 15 explicitly stated in Martini 3 recommended parameters: http://md.chem.rug.nl/index.php/component/kunena/7-mdp-options/6125-martini-3-recommended-simulation-parameters).

### Stage 6: NVT equilibration (`mdp/nvt_posres.mdp`)

- `integrator = md`, `dt = 0.005 ps` (5 fs — small for safe equilibration; Souza 2021)
- `nsteps = 200000` (1 ns total)
- `nstxout-compressed = 10000`
- `tcoupl = v-rescale`, `tau_t = 1.0 ps`, `ref_t = 310 310`, `tc-grps = Protein_Polysaccharide W_ION` (two coupling groups; Bussi-Donadio-Parrinello v-rescale: https://pubs.aip.org/aip/jcp/article/126/1/014101 — referenced in Martini 3 tutorial as the standard CG choice).
- `pcoupl = no`
- `gen-vel = yes`, `gen-temp = 310`, `gen-seed = -1`
- `constraints = none`; `refcoord_scaling = com`
- Position restraints on protein backbone (k = 1000 kJ/mol/nm²) and saccharide ring beads if the polysaccharide topology defines them.
- **Why dt=5 fs here, not 20 fs:** equilibration from a freshly built CG system can produce overlapping beads → instability. Souza 2021 and the Marrink lipid tutorial both recommend a short small-dt warm-up before going to 20 fs.

### Stage 7: NPT equilibration — two-step

- `mdp/npt_berendsen.mdp`: short (500 ps, dt = 10 fs) NPT with **Berendsen barostat** (`pcoupl = Berendsen`, `tau_p = 5.0 ps`, `compressibility = 3e-4`, `ref_p = 1.0`). Berendsen reaches target density fast but does NOT sample the correct ensemble — only for volume relaxation.
- `mdp/npt_crescale.mdp`: longer (5 ns, dt = 20 fs) NPT with **c-rescale** (`pcoupl = c-rescale`, `tau_p = 4.0 ps`, `compressibility = 3e-4`, `ref_p = 1.0`). Stochastic cell rescaling samples the correct isobaric ensemble.
- **Citation:** Bernetti & Bussi 2020 c-rescale (https://pubs.aip.org/aip/jcp/article/153/11/114107/199610) — the Martini 3 lipid tutorial (https://cgmartini.nl/docs/tutorials/Martini3/LipidsI/) explicitly recommends c-rescale with `tau_p = 4 ps` over Parrinello-Rahman for both equilibration and production now.
- **Why two-step instead of going straight to c-rescale or P-R:** Position restraints combined with Parrinello-Rahman are known to cause oscillations (GROMACS user list); Berendsen-then-c-rescale is the safest handoff.
- **Plan to also offer Parrinello-Rahman variant** (`tau_p = 12 ps`) as a commented-out alternative in `prod.mdp` for users who want the historically standard Martini 3 production barostat.

### Stage 8: Production MD (`mdp/prod.mdp`)

Planned parameters:

- `integrator = md`
- `dt = 0.020 ps` (20 fs — Martini 3 standard; Souza 2021)
  - **Caveat baked in:** if the system has high local NaCl and shows energy drift, drop to `dt = 0.015 ps` per Fábián 2022.
- `nsteps`: user-chosen, planned default 50,000,000 (1 µs CG time = ~4 µs effective due to ~4× CG speedup factor for Martini per Marrink/Tieleman convention).
- `nstxout-compressed = 50000` (every 1 ns)
- `nstenergy = 1000` (every 20 ps — fine enough for stress-tensor autocorrelation in §6)
- `nstlist = 20`, `cutoff-scheme = Verlet`, `verlet-buffer-tolerance = 0.005`
- `coulombtype = reaction-field`, `rcoulomb = 1.1`, `epsilon_r = 15`, `epsilon_rf = 0`
- `vdw-type = cutoff`, `vdw-modifier = Potential-shift-verlet`, `rvdw = 1.1`
- `tcoupl = v-rescale`, `tau_t = 1.0 ps`, `ref_t = 310 310`, `tc-grps = Protein_Polysaccharide W_ION`
- `pcoupl = c-rescale`, `tau_p = 4.0 ps`, `compressibility = 3e-4`, `ref_p = 1.0`, `pcoupltype = isotropic`
- `constraints = none`; `refcoord_scaling = com`
- `comm-mode = linear`, `comm-grps = Protein_Polysaccharide W_ION`, `nstcomm = 100`
- **Output stress tensor:** ensure `nstenergy = 1000` so off-diagonal pressure components (Pres-XY, Pres-XZ, Pres-YZ) are captured frequently — required for Green-Kubo viscosity in `scripts/analysis/stress_autocorr.py`.

### Stage 9: Analysis hooks

Planned `scripts/analysis/` Python tools (using MDAnalysis):

- **RMSD/RMSF** of protein backbone beads (`rmsd_rmsf.py`).
- **Radius of gyration + end-to-end distance** for polysaccharide chains (`rg_end_to_end.py`).
- **Contact maps** (protein-saccharide bead pairs within 0.6 nm, frequency-weighted; `contact_map.py`).
- **Persistence length** via Kratky-Porod worm-like-chain fit to bond-vector correlations (`persistence_length.py`) — methodology from Lutsyk 2025 hyaluronic acid paper and the chondroitin sulfate 2025 paper.
- **Stress autocorrelation → shear viscosity / G(t)** via Green-Kubo on Pres-XY/XZ/YZ from `gmx energy` (`stress_autocorr.py`) — methodology from Agrawal 2016 polyurea paper (https://onlinelibrary.wiley.com/doi/10.1002/polb.23976).
- **Network connectivity / gel metric** — graph of saccharide-saccharide bead contacts; report largest connected component, average coordination, percolation (`network_connectivity.py`).

---

## 3. Polysaccharide Compatibility Table

Master content for `references/polysaccharide_compatibility.md`. Columns: **Polysaccharide** | **Linkage(s)** | **Martini 3 status** | **Topology source** | **Key caveats** | **Primary citation**

| Polysaccharide | Linkage(s) | Martini 3 status | Topology source | Key caveats | Primary citation |
|---|---|---|---|---|---|
| **Cellulose** | β-1,4 D-Glc | Validated | polyply `martini3` lib (Lutsyk-Plazinski) + Moreira/Poma microfibril topology | Microfibril vs. single-chain: choose model based on crystallinity needed. Ring rigidified by constraints (15% scaling). | Moreira, Weber, Poma 2022 (https://www.mdpi.com/1420-3049/27/3/976); Grünewald 2022 carbohydrate paper |
| **Chitin** (fully acetylated) | β-1,4 GlcNAc | Validated (subset of chitosan model w/ DA=100%) | Hand-built `.itp` from Salinas-Pena 2025 supplementary materials | Charge neutral; H-bond pattern critical | Salinas-Pena et al. 2025, *Biomacromolecules* (https://pubs.acs.org/doi/10.1021/acs.biomac.5c00683) |
| **Chitosan** | β-1,4 GlcN (+ GlcNAc residues) | Validated (tunable DA) | Same as chitin; specify per-residue acetylation pattern | pH-dependent protonation: at pH < pKa ~6.5, GlcN-NH3+ is charged; specify deacetylation distribution explicitly | Salinas-Pena et al. 2025 |
| **Alginate** | β-1,4 ManA + α-1,4 GulA (M and G blocks) | Community / not yet in published Martini 3 paper as of May 2026 | Must be hand-parameterized following Grünewald 2022 canonical mapping; or look for community .itp on cgmartini.nl forum | Strong negative charge (COO−) — use polarizable water + SQ5 Na+ to avoid over-aggregation; M/G ratio and block structure affect Ca2+ egg-box behavior (Ca2+ bridging is NOT in stock Martini 3 — needs custom tuning) | Grünewald 2022 carbohydrate (methodology); user must validate against atomistic |
| **Hyaluronan (HA)** | β-1,4 GlcA + β-1,3 GlcNAc (alternating) | Validated | Lutsyk & Plazinski 2025 .itp | Single anionic charge per disaccharide; persistence length validated against experiment | Lutsyk & Plazinski 2025, *JPCB* (https://pubs.acs.org/doi/10.1021/acs.jpcb.4c08043) |
| **Chondroitin sulfate A** | β-1,4 GlcA + β-1,3 GalNAc-4S | Validated (preprint) | Chondroitin Martini 3 preprint .itp | Highly negative (carboxylate + sulfate per disaccharide); paper explicitly recommends bigger Na+ bead + PME + polarizable water to avoid over-aggregation | Chondroitin Martini 3 preprint 2025 (https://www.biorxiv.org/content/10.1101/2025.10.20.683363) |
| **Heparin / Heparan sulfate** | α-1,4 GlcN(S/Ac) + α/β-1,4 IdoA/GlcA, variably sulfated | NOT yet validated for Martini 3 | Hand-parameterize via Grünewald 2022 protocol, or use chondroitin paper as template | Most heavily charged GAG; full Martini 3 parameterization is community-pending. Use with caution. | (none Martini 3-specific yet — flag as research-gap) |
| **Dextran** | α-1,6 Glc (+ α-1,3 branches) | Validated | polyply `martini3` lib (DEX residue) | Branching requires custom seq file; statistical branching distribution must be hand-encoded | Grünewald 2022 carbohydrate; polyply tutorial (https://github.com/marrink-lab/polyply_1.0/wiki) |
| **Amylose** | α-1,4 Glc | Validated (Grünewald 2022) | polyply / manual | Helical structure preservation depends on dihedrals; use atomistic-derived dihedrals if accurate helix needed | Grünewald 2022 carbohydrate paper |
| **Amylopectin / Starch** | α-1,4 Glc + α-1,6 branches | Partially validated | Martini 3 thermoplastic-starch paper has parameters | Branched; complex; community model | "MARTINI Coarse-grained Force Field for Thermoplastic Starch Nanocomposites" (https://arxiv.org/html/2406.05243v1) |
| **Pectin** (homogalacturonan + RG-I/II) | α-1,4 GalA + side chains | NOT validated for Martini 3 | Would need hand parameterization | Heterogeneous structure; methylation degree variable; charged COO−; research gap | (none Martini 3-specific — flag) |
| **Agarose** | β-1,3 Gal + α-1,4 3,6-anhydro-L-Gal | NOT validated for Martini 3 | Would need hand parameterization | Anhydro sugar is non-standard; research gap | (none Martini 3-specific — flag) |
| **Carrageenan** (κ, ι, λ) | β-1,3 Gal-(O-sulfate) + α-1,4 3,6-anhydro-Gal | NOT validated for Martini 3 | Would need hand parameterization | Sulfate charges + anhydro sugar both problematic | (none Martini 3-specific — flag) |
| **Xanthan** | β-1,4 Glc backbone + trisaccharide side chains (Man-GlcA-Man) | NOT validated for Martini 3 | Would need hand parameterization | Side chains + double helix in solution; research gap | (none Martini 3-specific — flag) |
| **Pullulan** | α-1,6 connected α-1,4 maltotriose | Could be assembled from amylose-like building blocks; not explicitly validated | polyply with custom seq | Mixed α-1,4 / α-1,6; assemble from Grünewald 2022 monomer beads | (no dedicated paper — derivative) |
| **Glycogen** | α-1,4 Glc + α-1,6 branches (dense) | Same status as amylopectin; not explicitly validated | polyply with branched sequence | Heavily branched; tree-like; convergence issues likely | Adapt Grünewald 2022 + amylopectin methodology |

**Bottom-line guidance for the user (to be stated in `protocol.md`):** Cellulose, chitosan/chitin, hyaluronan, chondroitin sulfate, dextran, and amylose have publication-grade Martini 3 topologies. Alginate, heparin, pectin, agarose, carrageenan, xanthan, pullulan, and glycogen are research gaps as of May 2026 — they will require building custom topologies and (preferably) atomistic validation before publication.

---

## 4. SLURM Annotation Plan (`slurm/run_gpu.sh`)

Every line of the eventual script will be commented. Planned directives + planned comment content:

| Line | What it does | Tufts-specific? |
|---|---|---|
| `#!/bin/bash` | Shebang; bash interpreter. | No |
| `#SBATCH --job-name=cgmd_prod` | Job label in `squeue`. | No |
| `#SBATCH --partition=gpu,preempt` | Submit to `gpu` first, fall back to `preempt` if `gpu` is full. **Verified against Tufts docs** (https://rtguides.it.tufts.edu/dev/hpc/compute/partition.html). | **Yes** |
| `#SBATCH --time=2-00:00:00` | 2-day wall time, the max on both partitions. | **Yes (verified)** |
| `#SBATCH --nodes=1` | One node — GROMACS GPU-resident runs best single-node since `-update gpu` is incompatible with multi-rank domain decomposition (https://manual.gromacs.org/2024-current/user-guide/mdrun-performance.html). | No |
| `#SBATCH --ntasks=1` | One SLURM task; we use thread-MPI inside, not real MPI. | No |
| `#SBATCH --cpus-per-task=16` | 16 OpenMP threads per rank — typical CG sweet spot on a single GPU node. Adjust per node CPU count. | Verify on Tufts |
| `#SBATCH --mem=64G` | Memory; Martini systems are small, 64G is generous. | No |
| `#SBATCH --gres=gpu:a100:1` | Request 1× A100 GPU. **Tufts syntax** (verified via Tufts GPU docs). Alternatives: `h100:1`, `l40s:1`. | **Yes** |
| `#SBATCH --constraint="a100-80G"` | Optional: request the 80 GB A100. Mark as **commented out** by default — user enables if system is large. | **Yes** |
| `#SBATCH --output=logs/%x.%j.out` | stdout to `logs/<jobname>.<jobid>.out`. | No |
| `#SBATCH --error=logs/%x.%j.err` | stderr likewise. | No |
| `#SBATCH --mail-type=END,FAIL` | Email on end/fail. | No |
| `#SBATCH --mail-user=dylan.hendrixson@tufts.edu` | (Use Tufts email, not Gmail, per Tufts policy.) | **Yes** |
| `set -euo pipefail` | Fail fast on error / unset vars / pipe failures. | No |
| `module purge` | Clean modules. **Tufts recommended.** | **Yes** |
| `module load cuda/12.9.0` | Load CUDA toolkit. **Tufts ships this version per docs.** | **Yes (version may drift — verify with `module avail cuda`)** |
| `module load gromacs/<TBD>` | Load GROMACS with CUDA. **Module name not in public Tufts docs — user must verify with `module spider gromacs` on the cluster.** Plan to put a `# TODO:` comment beside this line. | **Yes (unverified)** |
| `nvidia-smi` | Print GPU status — Tufts explicitly recommends this in batch scripts. | **Yes** |
| `export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}` | Match OpenMP to SLURM allocation. | No |
| `export GMX_GPU_DD_COMMS=true` | (Only if multi-GPU later.) | No |
| `cd $SLURM_SUBMIT_DIR` | Run from submission dir. | No |
| `gmx grompp -f mdp/prod.mdp -c npt_crescale.gro -p topol.top -o prod.tpr -maxwarn 1` | Build run input. `-maxwarn 1` allows the one expected Martini reaction-field warning. | No |

**The `gmx mdrun` line** — every flag annotated:

| Flag | What it does |
|---|---|
| `gmx mdrun \` | Wrap for readability. |
| `  -deffnm prod \` | Default file naming. |
| `  -ntmpi 1 \` | Single thread-MPI rank — required for `-update gpu` (DD not supported with GPU-resident integration; see GROMACS docs). |
| `  -ntomp ${SLURM_CPUS_PER_TASK} \` | OpenMP threads on the CPU side. |
| `  -nb gpu \` | Non-bonded forces on GPU. Standard since GROMACS 2020. |
| `  -pme gpu \` | PME on GPU. Note: Martini 3 uses reaction-field, not PME, so this flag is a no-op for our `prod.mdp`. **Plan to leave it in for systems that switch to PME** (e.g., chondroitin sulfate w/ PME), and document this. |
| `  -bonded gpu \` | Bonded forces on GPU. Supported in single-rank GPU-resident mode. |
| `  -update gpu \` | Integration + constraints on GPU. **Major perf win** (Páll et al., heterogeneous parallelization). Incompatible with DD, virtual sites, free-energy w/ mass perturbation, Ewald surface correction, replica exchange, constraint pulling, orientation restraints. **For Martini 3 protein+polysaccharide systems none of these apply, so it is safe.** |
| `  -pin on \` | Pin OpenMP threads to cores — avoids thread migration on large NUMA nodes. |
| `  -pinoffset 0 -pinstride 1 \` | Pin starting at core 0, stride 1. |
| `  -gpu_id 0 \` | Use the first (and only) allocated GPU. SLURM will have masked the others. |
| `  -dlb no \` | Dynamic load balancing off — explicitly incompatible with `-update gpu`; documenting it instead of letting GROMACS auto-disable it. |
| `  -nstlist 20 \` | Override neighbor-list update frequency — Martini 3 standard. |
| `  -resethway \` | Reset performance counters at halfway point for accurate wallclock benchmarking. |
| `  -maxh 47.9 \` | Stop ~0.1 h before wall-time limit so the run checkpoints cleanly. `2-00:00:00 = 48 h → 47.9`. |
| `  -cpi prod.cpt -cpo prod.cpt -append` | Continue from checkpoint; append to existing logs/trajectories. Enables resubmission. |

Final block: `gmx check -f prod.xtc` and `du -h prod.*` — sanity-check the output before leaving the node.

**Tufts assumptions the user must verify** (planned to be listed at the top of the script in a comment block):

1. GROMACS module name — run `module spider gromacs` on a login node.
2. CUDA module version — run `module avail cuda`.
3. Email address — Tufts policy may require `@tufts.edu`; the user is on Gmail externally, but for SLURM mail-user use Tufts address.
4. Partition names — if Dylan has lab-private partitions (contributed nodes), they take priority over `gpu,preempt`.
5. GPU type choice — A100 is widely available; for very long runs the H100 / H200 give a 1.5–2× speedup but are scarcer.

`slurm/run_array_replicas.sh` — same script body wrapped in a SLURM array (`#SBATCH --array=1-5%2`) for running 5 independent replicas with `${SLURM_ARRAY_TASK_ID}` controlling the random seed in `gen-seed` (re-grompp per replica).

---

## 5. Per-Stage Validation / Sanity Checks (`docs/stage_validation.md`)

| Stage | Check | Tool | Pass criterion |
|---|---|---|---|
| Mapping (martinize2) | Bead count vs. residue count | grep on `.gro` | Matches expected for Martini 3 mapping (~4-to-1 heavy atoms per bead) |
| Mapping (polyply) | No floating chains, sequence length correct | `gmx check -s` | tpr builds without errors |
| Solvation | Water density | `gmx energy -f em.edr` | ~1000 kg/m³ ± 50 (Martini W density at 310 K) |
| Ion neutrality | Net charge | `grep qtot topol.top` | Total system net charge = 0.000 |
| Minimization | F_max < target | `em.log` | F_max < 100 kJ/mol/nm for steep; potential energy decreasing monotonically in last steps |
| NVT | Temperature equilibration | `gmx energy → Temperature.xvg` | Mean = 310 ± 2 K over last 200 ps; no drift |
| NPT (Berendsen) | Density convergence | `gmx energy → Density.xvg` | Stable plateau in last 200 ps |
| NPT (c-rescale) | Pressure mean + fluctuation | `gmx energy → Pressure.xvg` | Mean = 1.0 ± 5 bar; SD ~ 50–100 bar (CG is fluctuation-heavy, that's OK) |
| NPT (c-rescale) | Box-vector stability | `gmx energy → Box-X.xvg etc.` | Box vectors not drifting (>0.5%/ns indicates problems) |
| Production | No LINCS errors | `grep -i lincs *.log` | None (we set `constraints = none` so this should not appear; if it does, something is wrong) |
| Production | Conservation | `gmx energy → Total-Energy.xvg` | Drift < 0.1 kJ/mol/ns per atom (typical Martini criterion) |
| Production | No simulation explosions | `gmx check -f prod.xtc` | All frames readable, no NaN |
| Production | Protein structural integrity | RMSD of backbone | < 0.5 nm vs. minimized start (with ElNeDyn) |

For each, the user gets one `gmx` command to run and an expected numeric range.

---

## 6. Connection to Rheology / TPA (`docs/rheology_bridge.md`)

Dylan's wet-lab rheology and texture-profile-analysis (TPA) measurements yield mechanical observables — storage/loss modulus G′(ω), G″(ω), zero-shear viscosity η₀, characteristic relaxation time τ, hardness, gumminess, springiness. The CG-MD production trajectory provides direct atomistic counterparts:

1. **Shear modulus G(t) and zero-shear viscosity η₀** via the Green-Kubo relation η = (V/k_B T) ∫₀^∞ ⟨σ_αβ(0) σ_αβ(t)⟩ dt over the off-diagonal pressure-tensor components (Pres-XY, XZ, YZ). This is exactly what `scripts/analysis/stress_autocorr.py` will compute. Validated for CG polymer systems by Agrawal et al. 2016 polyurea benchmark (https://onlinelibrary.wiley.com/doi/10.1002/polb.23976). The frequency-dependent G*(ω) is the Fourier transform of G(t) and can be compared directly to oscillatory shear rheology measurements.
2. **Persistence length ℓ_p** (worm-like-chain fit to ⟨cos θ(s)⟩ along the polysaccharide contour) is the molecular-scale antecedent of the gel's elastic modulus via the affine network theory: G ~ k_B T ρ ℓ_p² / (ξ⁴) where ξ is the mesh size. Lutsyk 2025 (hyaluronan) and the chondroitin sulfate 2025 paper both report ℓ_p ~ 8–10 nm with Martini 3, consistent with experiment.
3. **Network connectivity / percolation** from `network_connectivity.py` — the size of the largest connected component of the saccharide-saccharide contact graph, the average coordination number, and onset of percolation as a function of concentration are direct predictors of whether the system will gel macroscopically. The TPA hardness scales with the elastic backbone fraction of this network.
4. **End-to-end distance distributions** and **radius of gyration scaling with chain length** (`rg_end_to_end.py`) give the Kuhn length and confirm whether the polymer behaves as a Gaussian coil, semi-flexible chain, or rod — distinguishing among the regimes that produce different macroscopic rheology (Rouse vs. reptation vs. semi-dilute).

Non-equilibrium MD (NEMD) — specifically applying a steady shear via `deform` or `lj-cosine-shear` and reading off η = σ_xy / γ̇ — is the alternative route and may be added later if equilibrium Green-Kubo proves to have unacceptable noise (a known limitation of MD viscosity at low shear). Planned to be left as a "future work" stub in `docs/rheology_bridge.md`.

---

## 7. Open Decisions the User Must Resolve Before Implementation

These will go in a "BLOCKERS" section of `protocol.md`:

1. **GROMACS module name on Tufts.** Run `module spider gromacs` on a Tufts login node. Pick the newest version that has CUDA + AVX2 build (likely something like `gromacs/2024.x-cuda` or a Spack-built name).
2. **CUDA toolkit module version.** `module avail cuda` to confirm `cuda/12.9.0` is still the recommended pairing.
3. **Lab-private partition.** Does Dylan have access to a contrib partition (e.g., the lab owns nodes)? If yes, prefer that; preempt is a fallback.
4. **Protein source.** PDB (which entry?) or AlphaFold (which UniProt accession)? Affects martinize2 prep.
5. **Specific polysaccharide(s) for first system.** Pick from the validated set (cellulose, chitosan, hyaluronan, chondroitin, dextran, amylose) for first publication-grade run. If alginate is needed first, accept that custom parameterization + atomistic validation will be required.
6. **Polarizable water vs. standard W.** Required if highly charged polysaccharide is used. Default to standard W; switch to polarizable if over-aggregation is observed.
7. **Ion bead size.** Default SQ5 Na+/Cl- for charged-polysaccharide systems, TQ5 for neutral. Confirm.
8. **Elastic network vs. Gō-Martini choice per protein.** Default ElNeDyn; switch to Gō only if conformational change is biologically expected.
9. **Production length.** Plan default 1 µs CG time × 5 replicas = 5 µs aggregate. Confirm with Dylan whether that's adequate for the rheology observables he needs to converge.
10. **GPU type preference.** A100 default. H100/H200 if accessible — set the `--gres` line accordingly.

---

## 8. Critical Files and Risks

**Files most likely to need iteration:**

1. `mdp/prod.mdp` — barostat (c-rescale vs P-R), dt (15 vs 20 fs) and coupling group definitions are tuned by trial-and-error per system. This file will be edited the most.
2. `topology/<polysaccharide>.itp` — for any non-validated polysaccharide (alginate, heparin, pectin, agarose, carrageenan, xanthan, glycogen) the topology will require manual construction following Grünewald 2022 protocol + atomistic validation. **This is the single largest research risk.**
3. `slurm/run_gpu.sh` — module names and GPU flags will be revised the first time the user actually submits on Tufts and finds out what `gromacs/...` module loads.
4. `scripts/analysis/stress_autocorr.py` — Green-Kubo viscosity is notoriously noisy at the timescales we can afford in CG-MD; this script is likely to undergo significant tuning (block averaging, hybrid Green-Kubo method from arXiv:2512.04546).
5. `scripts/03_build_polysaccharide.sh` — polyply gen_seq for branched polysaccharides (dextran, glycogen) is nontrivial.

**Failure modes to watch for:**

- **Over-aggregation of charged polysaccharides** — standard Martini 3 + TQ5 ions tend to over-bind carboxylates/sulfates. Mitigation: switch to SQ5 Na+, polarizable water, optionally PME.
- **dt=20 fs instability** in systems with high local ion concentration. Mitigation: drop to 15 fs (Fábián 2022).
- **`-update gpu` silently disabled** if any unsupported feature is in `prod.mdp` (e.g., user adds a position restraint via pull code). Verify with `grep -i "gpu" prod.log` after the first few hundred steps.
- **Berendsen → c-rescale handoff** sometimes shows a brief pressure spike. Mitigation: 500 ps Berendsen → 1 ns c-rescale buffer before production; do not start production directly from Berendsen output.
- **ElNeDyn over-rigidifying** the protein, masking biologically relevant dynamics. Mitigation: compute backbone RMSF and check it has a reasonable range (~0.1–0.3 nm); if too flat, lower `-ef` to 500 or switch to Gō.
- **Polysaccharide topology errors** for hand-built models — manifest as immediate explosion in EM or NVT. Mitigation: build short oligomer (DoP=4) first, EM it, run 1 ns NVT, confirm geometry sane, then scale up.
- **Long Green-Kubo viscosity not converging** — known noise issue with stress autocorrelation. Mitigation: longer trajectories, multiple replicas, block averaging; consider NEMD as a fallback.

---

## 9. Citations Bound to Decisions (summary)

| Citation | What it justifies |
|---|---|
| Souza et al. *Nat. Methods* 2021 (https://www.nature.com/articles/s41592-021-01098-3) | Martini 3 baseline; dt=20 fs; epsilon_r=15; reaction-field cutoff 1.1 nm; v-rescale thermostat with tau_t=1 ps and separate coupling groups |
| Kroon et al. *eLife* 2023 (https://elifesciences.org/articles/90627) | Use of martinize2 + vermouth for unified topology generation; flags `-ff martini3001 -dssp -elastic` |
| Souza et al. 2024 GōMartini 3 preprint (https://www.biorxiv.org/content/10.1101/2024.04.15.589479) | Alternative `-go` flag with contact-map for large conformational changes |
| Grünewald et al. *Nat. Commun.* 2022 (https://www.nature.com/articles/s41467-021-27627-4) | polyply gen_params / gen_coords as canonical polymer/polysaccharide topology+coord builder |
| Grünewald et al. *JCTC* 2022 carbohydrate paper (https://pubs.acs.org/doi/10.1021/acs.jctc.2c00757) | Bead types and canonical mapping for all monosaccharides; validation for cellulose, dextran, amylose |
| Lutsyk & Plazinski *JPCB* 2025 (https://pubs.acs.org/doi/10.1021/acs.jpcb.4c08043) | Hyaluronan Martini 3 .itp; persistence-length validation methodology |
| Salinas-Pena et al. *Biomacromolecules* 2025 (https://pubs.acs.org/doi/10.1021/acs.biomac.5c00683) | Chitosan/chitin with tunable acetylation; pH-dependent protonation handling |
| Chondroitin sulfate Martini 3 preprint 2025 (https://www.biorxiv.org/content/10.1101/2025.10.20.683363) | Charged-GAG handling — bigger Na+ bead, polarizable water, optional PME |
| Pedersen et al. *ACS Cent. Sci.* 2025 — Martini 3 Lipidome (https://pubs.acs.org/doi/10.1021/acscentsci.5c00755) | Use updated lipid parameters; reaffirms c-rescale as production barostat choice |
| Wassenaar et al. *JCTC* 2015 (https://pubs.acs.org/doi/10.1021/acs.jctc.5b00209) | insane methodology (for future membrane addition) |
| Yesylevskyy et al. *PLoS Comp. Biol.* 2010 (https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1000810); Pedersen 2024 polarizable water (https://www.sciencedirect.com/science/article/abs/pii/S0927775724024002) | Switch to polarizable water for high-charge systems |
| Marrink et al. *JPCB* 2007 (original Martini water/antifreeze) | Antifreeze beads only needed at T < 290 K |
| Bernetti & Bussi *JCP* 2020 (https://pubs.aip.org/aip/jcp/article/153/11/114107/199610) | c-rescale barostat — correct ensemble fluctuations; `tau_p = 4 ps` |
| Bussi, Donadio, Parrinello *JCP* 2007 v-rescale thermostat | Stochastic velocity-rescaling rationale |
| Fábián, Thallmair, Hummer *JCP* 2022 (https://pubs.aip.org/aip/jcp/article/157/3/034101) | TQ5 ion timestep limit; rationale for SQ5 Na+ in salt-heavy systems |
| Páll et al. — heterogeneous parallelization (https://manual.gromacs.org/2024-current/user-guide/mdrun-performance.html) | GPU-resident `-update gpu -bonded gpu`; single-rank ntmpi=1 requirement |
| GROMACS 2024 manual (https://manual.gromacs.org/2024-current/) | All mdrun flag semantics; `-update gpu` incompatibility list; `-dlb no` requirement |
| Agrawal et al. *J. Polym. Sci. B* 2016 (https://onlinelibrary.wiley.com/doi/10.1002/polb.23976) | Green-Kubo viscoelasticity from CG-MD as bridge to rheology |
| Garay, Machado, Verli, Pantano *JCTC* 2024 SIRAH Late Harvest (https://pubs.acs.org/doi/10.1021/acs.jctc.3c00783) | Brief alternative for comparison; SIRAH has glycan models but is out of scope here |
| Tufts HPC docs (https://rtguides.it.tufts.edu/hpc/compute/gpu.html and https://rtguides.it.tufts.edu/dev/hpc/compute/partition.html) | SLURM partition names, --gres syntax, 2-day wall-time limit |
