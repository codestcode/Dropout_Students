# Scope and Limitations

## Project Scope
- **Included:** End-of-first-year binary dropout prediction on UCI 697 (`n = 4,424`), 5 traditional ML models, 2 PyTorch neural networks, complete model export bundles, automated `pytest` & parity verification, FastAPI REST API, and full academic documentation.
- **Preserved Separately:** Original 3-class experiments (`drafts/project.ipynb`), `Enrolled` recall boosting (`drafts/enrolled_boost_experiments.ipynb`), and confirmed-outcomes binary experiments (`drafts/binary_dropout_vs_graduate.ipynb`).

## Key Limitations
1. **Single-Institution Historical Dataset:** UCI 697 originates from a Portuguese higher-education institution; deploying at a different university requires re-calibrating categorical codebooks (`Course`, `Application mode`, `Nacionality`) and retraining on local student records.
2. **Mid-Degree Ambiguity (`Enrolled` Class):** Some `Enrolled` students labeled `0 = Not Dropout` may eventually drop out in later semesters, creating irreducible label noise near ~89–90% accuracy.
3. **End-of-Year Timing:** Using Semester 1 and Semester 2 curricular units achieves strong accuracy, but cannot predict dropout before Semester 1 begins (an enrollment-only model would require dropping curricular features).
