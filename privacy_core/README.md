# SADC upload privacy

This package implements the separately budgeted mechanism in the paper’s *Privacy Analysis*. It covers uploads from honest clients after admission. It contains no training pipeline, client selection policy, model weights or datasets.

## Mechanism

- `UploadChannel` clips the joint update, applies a discrete cosine transform and block projection, then adds Gaussian noise. Reconstruction uses the perturbed vector and the public encoding layout.
- `UploadBudget` records a charge for each client before noise generation. Once committed, the charge remains in the ledger even if noise generation fails or the server rejects the upload.
- `verify_pair` checks the exposed encoding metadata and the distance between two encoded means at one shared history. Its output is a private diagnostic.

The session bound covers up to 100 releases per client. The per-round noise control and the cumulative session allowance serve different purposes. Accounting assumes one trusted ledger across restarts, with stable client identities and protection against rollback.

## Scope of the guarantee

The analysis bounds changes in one client’s encoded mean under the paper’s comparison relation. At each shared history, exposed information such as participation, norms, controls and layout must have matching conditional distributions. The guarantee assumes ideal independent Gaussian draws. It does not cover arbitrary record replacement or certify the finite-precision sampler.

The checks in `verify.py` use synthetic tensors and temporary ledgers. They cover encoding, noise calibration, cumulative charges, restart behavior and receipt consistency. They cannot establish the assumptions for every history of an external training system.
