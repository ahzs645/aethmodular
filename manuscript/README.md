# Manuscript tooling

The connected citation implementation is documented in
[`citations/README.md`](citations/README.md).

The HIPS paper, with figures drawn from the gallery's data and a build for Word
and Researcher, is in [`hips/`](hips/README.md).

Keep editable manuscript masters outside generated-output directories. Treat
journal-styled CSL documents as reproducible deliverables, not metadata
authorities. The source library, conversion scripts, CSL styles, and regression
tests belong under version control; temporary renders and local coauthor copies
do not.
