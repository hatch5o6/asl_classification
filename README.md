# Learnable Joint Pruning in Isolated Sign Language Recognition

All files are written to be run from inside the root folder of the repo 'asl'. (If yours is called something different, you may need to change some file paths).
#TODO -- fix this soon.

# Requirements
```
pip install -r requirements.txt
```

For hyperparameter sweep, install:
```
pip install optuna
pip install optuna-integration[pytorch_lightning]
```


### Data
Data is saved in the shared folder ~/groups/grp_asl_classification/nobackup/archive/AUTSL/ on the super computer
You'll need to make some data manifest files:
```
sh sh/make_data_sets.sh
```

## License and release scope

Original project software is licensed under the [MIT License](LICENSE).
Third-party code and dependencies retain their own licenses and any applicable
copyright and attribution requirements.

The planned public release is limited to source code, configuration files, and
generic landmark-index JSON files. It excludes benchmark videos, per-video
landmarks, signer metadata, predictions, and model checkpoints. Dataset-derived
files in this working repository are not automatically part of the planned
release or covered by the project license.

Obtain [AUTSL](https://cvml.ankara.edu.tr/datasets/),
[ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/), and
[GSL](https://vcl.iti.gr/dataset/gsl/) independently and follow their respective
access and use conditions. The MIT license does not grant rights to these
datasets or override their restrictions. Final release-file screening and
third-party code provenance and notice checks remain pending.

## Repository tracking

Track source code (including `src/analysis/`), tests, experiment configurations,
required launch lists and manifests, data-download helpers, generic landmark-index
lists, and skeleton topology. Keep datasets, split and class-label CSVs, signer
maps, derived diagnostics, checkpoints, predictions, scheduler logs, generated
plots, manuscript files, editor backups, and scratch test queues local.

Generate the excluded CSVs with the dataset-preparation scripts in `src/data/`
and `sh/` after obtaining the source datasets. Obtain AUTSL's class-label CSV from
the official release using `data/download_data/download_class_ids.sh` and place it
at `data/SignList_ClassId_TR_EN.csv`. Generate signer maps locally with
`src/data/build_signer_map.py` if needed. Analysis and figure scripts also require
local experiment outputs; these are not bundled with the code release.

Run the lightweight regression checks with
`python -B -m unittest discover -s tests`. The tracking tests check ignore rules
and the current Git index without needing benchmark data or a GPU.

Untracking a file does not remove it from earlier commits. Before publishing the
repository history, review those commits or prepare a clean, allowlisted release
without the old history. Local copies of excluded files are retained.
