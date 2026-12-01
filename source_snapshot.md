# Local paper-training extension

The existing YoloWebAgentStarter source and its existing attribution remain unchanged.
On 2026-11-25 the user explicitly authorized a local extension beyond the original
Community scope, for He Fei's thesis head-pose experiments.

New files: backend/app/paper_training.py, scripts/paper_train.py,
frontend/src/api/paperTraining.ts, frontend/src/components/training/PaperTrainingPanel.tsx.
The trainer was authored in the user's learning workspace. Its rotation-label convention
was checked against https://github.com/thohemp/6DRepNet commit
464b2ba55c3d9b3d3b707c6271cf329a983ded20. No Enterprise code is used.
Implementation assumptions are recorded in docs/paper-reproduction.txt.
Paper experiment metadata is version-local JSON under the existing data directory,
separate from YOLO dataset schemas and SQL records. Original archives stay read-only.
