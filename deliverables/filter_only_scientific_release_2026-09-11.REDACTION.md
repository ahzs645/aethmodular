# Redaction of filter_only_scientific_release_2026-09-11

On 14 Dec 2026 this release was reissued with personal details removed: the
repository is public, and archival path fields carried a home directory and a
Google Drive account name. Paths into the repository became repo-relative, other
home-directory paths became `~/`, and the Drive account became
`GoogleDrive-<account>`. The same substitutions were applied to string columns in
six parquet tables (values, schema and metadata otherwise identical).

Every sha256 the release records (manifests, `source_origins.json`,
`release_manifest.json`, `release_checks/tested_numerical_files.json`,
`inventory_manifest.json`) was re-chained to the redacted bytes, so the release
verifies against itself. `reproduce.py` passes and prints the same summary as
before. The zip and its `.sha256` were rebuilt from the folder (same entries and
order; changed entries are dated 2026-12-14).

Files whose bytes changed (32: 27 redacted, the rest only re-chained hashes):

| File | Original sha256 | Redacted sha256 |
|---|---|---|
| `README.md` | `eeab55822f65586035e87765d39c9873059917573393775af9a4911f9e2b7f9b` | `20e69840ff9823ba4da0b78a98711b8d4f80f0f4d7d40455bee67ee6ed4bd361` |
| `data/diagnostic/analysis_points.parquet` | `b2303fbd424b1a39822d87dc6c51d8f93bd426f5a753dfa1afbb6a40d9313396` | `1bd862a0eb1765e66afb894de042ea5a5c7e06f182a0bad7e11fba1d5daa0d02` |
| `data/diagnostic/chemspec_group_adjudication.csv` | `fa24e85d79969568abc3bd4ef9c21b922291b6446eafc64918f62ab2c611a51e` | `aa70ad7a9facc4564365c298d6e9dd2a56b58e0b2e435fd180a815e2abf4531a` |
| `data/diagnostic/chemspec_group_adjudication.parquet` | `7f133602516937c91a4c8de24971c45157e68b71d92d3baf3717061c5c37d738` | `79dd856b1d973722e358bd9cda1d023e8f3cf789c2be2f6762434ac0b1567b50` |
| `data/diagnostic/chemspec_source_to_unified.csv` | `b62c019334dedca9705a4febb928a1adf3b98e64a373f1659f3770b4fee7e277` | `8c0cd96b8104c1e6800733c98941cee061defee3fc75cc5e53fbe17781f8a2cd` |
| `data/diagnostic/chemspec_source_to_unified.parquet` | `283b1285920fd4377583a411cf8994eb47a4f8c76bfa20ef51e798488008865c` | `35eb525e8e7b1c53e841a2a91b359ec23372445827c59222686d712e6b84fa2e` |
| `data/diagnostic/earlier_chemspec_ec_rows.parquet` | `fd64731c26d4cc093a33bb5c1070a1c99e4eb8bee01eb33f333cea6df0eb1bbf` | `3ba75ee683ef275552c0f63abaed87e1eef7f69d0c16bf71ab42fab9b797b240` |
| `data/diagnostic/earlier_collection_bounds.csv` | `62d85622ec304fc1941d84f2e386ad78acc4f7a1cf9c6d393ea9f84a1bbc2768` | `40ca9dc70a330a7b74fa9461ef4fabf62741167a4d9972c356c7d5dfa9e42e2e` |
| `data/diagnostic/earlier_collection_bounds.parquet` | `b8db34969c17e0e5ff8730c28dbaca94a4d06ae30291e659d10a3f0002435b86` | `ca948befef2f2f11b867f4b38890c75eeebdbb62ea32c8e38f9e092610dc5fd0` |
| `data/diagnostic/evidence_recovery_queue.csv` | `d3b10c6542d3ae7415896dbbccbadbbe21c22c4789530c9632d1708357fa2e84` | `b664afbd5fbcea390850cf6c6170c54d280e8bb14fdb08ea0122d8f0f27433f5` |
| `data/diagnostic/evidence_recovery_queue.parquet` | `9c863f09c134fb04d913382848704fbc9fd8b9cb2bc7d928d1be78665c823c9e` | `606af83d9edce4dfb43806fc9a73c8cc6595c2ca77087779034b6199a211b929` |
| `data/diagnostic/manifest.json` | `07ddf2f32c27dbeb0f63a86a4badfbfaefffc26b782406c9e4ed73b731375332` | `3d8f3c870dc90294447827d21fe68e64aa16ca9a53aa9274e1ce4ebdf434e8c4` |
| `data/proportionality/USPA-0257_evidence_package.md` | `2d593f8f3109e622d10c04e55a5e65736f4d531fc6420535b25df88d78384b75` | `ee200c8a52e34ea48305431be8e6c7a65c70d8f02601b8fa50cff26a388c7445` |
| `data/proportionality/USPA-0257_evidence_sources.json` | `50a235304ff594c669b5e28a0819865ecd6001726d3988ed8bedb2f6a9227c4a` | `fc622ef6f939347ce3def6b38effda26e3e2c7684eefceff5df1d5afa8b863a2` |
| `data/proportionality/USPA-0257_filter_evidence.json` | `1b4006dff8f13ca36583c75f7beae9691349143b0ed5987af834cb4096194ebc` | `f6cf069c84c96ded3a8fee5962bb579531950668ba20b906b4ef2addf92403bb` |
| `data/proportionality/manifest.json` | `3691018d9f0d683c62cf840b369eff3b210c6efd9bb76e3460f19f32f625a6b6` | `79ebca4a72cbe9885ffacbea897791c4fbae5df2e900576d584367d05601abed` |
| `data/proportionality/prefit_freeze.json` | `31aa8f95952f4642f61b93c99df3b41c135041f4fdf49ed9f520c449829b6796` | `82e5bd2e69766fc9df0aafd6975dc27afd5d2df3f574c1b554dec0ecccfa906b` |
| `data/proportionality/proportionality_temporal_transfer_report.md` | `4e1bae5b99fcaf609915de05952b920acbacfb35ffa6491eaf7b4d02289d8dae` | `d41e681d50baa7d8ffd1badfcec5185db5f1ffdfadf821ce8c873d0d764c8aa9` |
| `data/proportionality/upstream_questions_v2_draft.md` | `93bc40a264b37aa42ddbba05cf6328e42c9f870b510d8bd7d752fd21f40df33a` | `f2650f334b52278a58b63f4abea256291c98cbe3a2060847b848f4ca01126af8` |
| `data/stability/CHTS-0658_source_metadata.csv` | `7d928559a168ac5e26f0921d6068736af59a5d586f9e7c46e1990879f5910093` | `9575e0a459337fe1b29cbe17b803c259efe51c7326cd995d072449e67d5d5480` |
| `data/stability/CHTS-0658_unified_row_links.csv` | `efcc5b0b1e2baf74c3d33d9d40c392f9706fa6f44f204b3534f6ea0374011820` | `ff208f924aaf45868e9fc831e3b4d7914898666ea41cc35f1130512bee069816` |
| `data/stability/USPA-0257_candidate_retrieval.json` | `f020368c033871fdbff15b84ecb20db2f764c182357383866546ee6655edf63f` | `d1fd89f3f236874dbb38cd688c09d65483e83325fb5e37079caf9eecb58a3877` |
| `data/stability/filter_relationship_stability_report.md` | `c7f6a4ee9f37cae6d5f7783b9d0cf0b5d0a37198d88c4b73a0b6b63a3f7f5148` | `84ec19d8a15a5df1143d300c56338bbfc069f9830fe2edf7d19720a05d197cc9` |
| `data/stability/manifest.json` | `ab396f7d4176dcdae6ed8715dfe04d425c36725edc3ac44305fe83b168d36cfe` | `a51fe98a29ab7a7e6d03b4a2a67e4b922c661cab96d25489b1a712f7a4aab7c0` |
| `data/stability/prefit_freeze.json` | `ed371310489ad560e11cb94e9c4891df136fb1863f9c25ef6e65f490a6e2ed09` | `bcac84a3be83e1b1d4e4d162b9efde7394f2e7d598dd7c0af343c6ecdd8bd999` |
| `data/stability/upstream_ChemSpec_question_packet.md` | `42a877289afc1e57d1a3f8bc0050bda6e85ed738058436530b74d74acbb0c4f3` | `cad1c9529509a3e7382c03efe1f1e50a96df016a77dc5290142944f0f33703b9` |
| `figure_ledger.csv` | `b20b9858d3ed4957e69e39f31e322c9aaebc6efd1bbd3896ee8dfe2ea2d4bbeb` | `d67e2838a7b1d0356884fa1e7a54202384f3b421e5bed253609d903512d7b199` |
| `inventory_manifest.json` | `aaaec9ff33ab7ed14ed00213e4e98b195a5226f24b974128acfcba7d6430c5e1` | `3e37c4be48a9ac2ce5c88bb346fe61576a29b99cac48cf439e5c9a8b79cf5512` |
| `release_checks/tested_numerical_files.json` | `676a8ec401a2eb26bbaec7e32203d862f47e2e1469c7de81341c517de75fed78` | `c5da40a87acb719242ef02b64043242c77ac7d0a6b013e41f663403233251968` |
| `release_manifest.json` | `008ce27544c66ac0cf48ca94129d4a9a8ee961e752525f9d7552b20ff795f4fc` | `c25b7bf71718cf41a2d2fcdbf106054e021b935d91de417ef0112912a09db453` |
| `scripts/pls_transfer.py` | `70cb55e1ab6aebb067fc448ef55e77a0818db25763cdaccec0127373ca4fb466` | `514ff259920b5692a1a465d0db9c4bccdadaa4c922ccf4dadc5fbfa2bcac4283` |
| `source_origins.json` | `2e0258e402a724105be8e3345aefcd259e80d46dd63b8e491ac97c62aaad9d9d` | `d542ef1ba6f23f8f16de1fa88a82743a4b5cb6dbe42e04a5a9270deb177bef65` |
