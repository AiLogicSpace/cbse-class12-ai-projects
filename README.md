# CBSE Class 12 AI (843) — Practical Board Exam Projects

Three complete, working AI projects for CBSE Class 12 Artificial Intelligence
(Subject Code 843) practical/project submission, each following the official
**AI Project Cycle** (Problem Scoping → Data Acquisition → Data Exploration
→ Modelling → Evaluation → Deployment) as required in the project logbook.

Each project includes real, runnable machine learning code (not a mockup),
a Streamlit dashboard for a live viva demonstration, and a separate
CBSE-format logbook Word document in `docs/`.

## Projects

| # | Project | AI Technique | Folder |
|---|---------|-------------|--------|
| 1 | Student Exam Score Predictor | Regression (Linear Regression) | `project1_student_score_predictor/` |
| 2 | Disease Prediction System | Classification (Random Forest) | `project2_disease_prediction/` |
| 3 | Movie Recommendation System | Recommendation (Content-Based Filtering) | `project3_movie_recommender/` |

## Quick Start (any project)

```bash
cd project1_student_score_predictor        # or project2_.../project3_...
pip install -r requirements.txt

# Project 1 only — generate the synthetic dataset first:
python generate_data.py

# Train the model (Projects 1 & 2):
python train_model.py

# Launch the live demo dashboard:
streamlit run app.py
```

Project 3 (Movie Recommender) does not require a separate training step —
just install requirements and run `streamlit run app.py` directly.

## Logbook Documentation

The `docs/` folder contains one Word document per project, following the
CBSE AI Project Cycle logbook format:

- `docs/Project1_CBSE_Logbook.docx`
- `docs/Project2_CBSE_Logbook.docx`
- `docs/Project3_CBSE_Logbook.docx`

Each covers: Problem Scoping (4Ws table), Data Acquisition, Data
Exploration, Modelling, Evaluation, Deployment/Conclusion, and
Bibliography — ready to adapt with the student's own name, school details,
and any personal observations from running the project.

## Viva Tips (for students)

- Be ready to explain **why** you chose Regression / Classification /
  Recommendation for your problem (i.e., is the output a number, a
  category, or a ranked list?).
- Know your evaluation metrics by heart for your project (e.g., R² for
  regression; Accuracy/Precision/Recall for classification).
- Be able to run the Streamlit demo live and explain each input field.
- Understand that the datasets here are either synthetic (Project 1) or
  well-known public teaching datasets (Project 2: scikit-learn's built-in
  Breast Cancer dataset; Project 3: a custom movie dataset) — examiners
  often ask "where did your data come from?"

## License

MIT — see `LICENSE`. Educational use for CBSE AI (843) coursework.
