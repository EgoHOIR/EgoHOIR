"""EgoHOIR dataset preparation toolkit.

Public entry points:
  datasets.manifest   frozen Source Manifest loading/validation
  datasets.adapters   per-source DatasetAdapters (HOT3D/HOI4D/H2O/FPHA)
  datasets.download   download planning + resumable fetching
  datasets.prepare    unified preparation CLI (also runnable as a script)
  datasets.verify     dataset verifier CLI
  datasets.artifacts  what the four above share: the completion marker of a
                      built clip, its provenance check, a file's sha256

See docs/datasets.md for the user guide.
"""
