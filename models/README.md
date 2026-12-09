# Trained model checkpoints

Model 1 checkpoint is included at `models/model1/character_features.pt` (4.39 MiB). It is the selected scratch Transformer checkpoint.

The MARBERTv2 checkpoints are stored in the project's shared Google Drive folders because each file is about 621 MiB, above GitHub's regular per-file limit. Download the exact file from the corresponding folder before running the app or notebook:

- Model 2: [`model.safetensors`](https://drive.google.com/drive/folders/1HtnU8o_HCcw4RLhxzSorrUQPFHhOw4a0)
- Model 3: [`model3_multitask_best.pt`](https://drive.google.com/drive/folders/1SSBlUG5I84EW7lXSSCCkePHn7nMlIJYI)
- Model 1 original shared folder: [Drive folder](https://drive.google.com/drive/folders/1xdvkQJiGx3VymHEZug98h9KlBXw2iD_1)

The app notebook downloads from these folders after Colab Drive access is configured. The large model files are not duplicated in Git history.
