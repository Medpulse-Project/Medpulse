# Pre-publication release gate checklist — author approval required

- [x] Consolidate all 27 original Experiment 1–6 Python files from full archive; preserve source unchanged.
- [x] Include nine additional original v4 E7–E10 Python analysis scripts.
- [x] Verify S1–S41 are present exactly once and parse.
- [x] Include the original E6 run script and a requirements file.
- [ ] Obtain latest `main.tex` from Overleaf and synchronize the updated manuscript/figures.
- [ ] Remove or parameterize hard-coded `/mnt/data/` paths and legacy partner dataset dependencies in archived code.
- [ ] Implement and verify an independent public CMS raw-data import and 1,000-patient split selection recipe.
- [ ] Perform a complete fresh end-to-end experiment run, including E7–E10, from the actual release files.
- [ ] Verify all 41 published supplements against current final manuscript tables.
- [ ] Conduct human review of privacy, confidentiality, third-party dataset redistribution, intellectual-property rights, and licenses.
- [ ] Finalize author names, funding, IRB, CRediT, conflicts, AI disclosure, and acknowledgments.
- [ ] Prepare versioned GitHub release and Zenodo archive/DOI after approvals.

**Do not claim this ZIP is a publish-ready or independently reproducible release yet.**
