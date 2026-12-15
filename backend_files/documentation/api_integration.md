# FastAPI & Next.js Integration Guide

## 1. Starting the Backend Locally
```powershell
cd "d:\habeba\habeba\new work of DOM\project-uni\neural_network_backend"
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

- **Base URL:** `http://localhost:8000`
- **Swagger Docs:** `http://localhost:8000/docs`

## 2. Available Endpoints

| Method | Endpoint | Purpose |
| :---: | :--- | :--- |
| `GET` | `/health` | Returns backend status (`"ok"`) and `models_loaded` flags for `mlp` and `tabular_resnet` |
| `GET` | `/models` | Returns `{"models": ["mlp", "tabular_resnet"]}` |
| `POST` | `/predict/mlp` | Runs binary dropout inference using the 5-fold Regularized Tabular MLP |
| `POST` | `/predict/tabular-resnet` | Runs binary dropout inference using the 5-fold Entity-Embedding Tabular ResNet |

## 3. Sample Request (`POST /predict/mlp` or `POST /predict/tabular-resnet`)
```json
{
  "marital_status": 1,
  "application_mode": 17,
  "application_order": 5,
  "course": 171,
  "daytime_evening_attendance": 1,
  "previous_qualification": 1,
  "previous_qualification_grade": 122.0,
  "nationality": 1,
  "mothers_qualification": 19,
  "fathers_qualification": 12,
  "mothers_occupation": 5,
  "fathers_occupation": 9,
  "admission_grade": 127.3,
  "displaced": 1,
  "educational_special_needs": 0,
  "debtor": 0,
  "tuition_fees_up_to_date": 1,
  "gender": 1,
  "scholarship_holder": 0,
  "age_at_enrollment": 20,
  "international": 0,
  "cu_1st_sem_credited": 0,
  "cu_1st_sem_enrolled": 6,
  "cu_1st_sem_evaluations": 6,
  "cu_1st_sem_approved": 0,
  "cu_1st_sem_grade": 0.0,
  "cu_1st_sem_without_evaluations": 0,
  "cu_2nd_sem_credited": 0,
  "cu_2nd_sem_enrolled": 6,
  "cu_2nd_sem_evaluations": 6,
  "cu_2nd_sem_approved": 0,
  "cu_2nd_sem_grade": 0.0,
  "cu_2nd_sem_without_evaluations": 0,
  "unemployment_rate": 10.8,
  "inflation_rate": 1.4,
  "gdp": 1.74
}
```

## 4. Sample Response
```json
{
  "model": "mlp",
  "predicted_class": 1,
  "predicted_label": "Dropout",
  "dropout_probability": 0.914235,
  "not_dropout_probability": 0.085765,
  "threshold": 0.5
}
```

## 5. Connecting from Next.js + TypeScript

Create a typed API client (e.g., `lib/dropoutApi.ts`) in your Next.js app:

```typescript
export interface StudentFeaturesPayload {
  marital_status: number;
  application_mode: number;
  application_order: number;
  course: number;
  daytime_evening_attendance: 0 | 1;
  previous_qualification: number;
  previous_qualification_grade: number;
  nationality: number;
  mothers_qualification: number;
  fathers_qualification: number;
  mothers_occupation: number;
  fathers_occupation: number;
  admission_grade: number;
  displaced: 0 | 1;
  educational_special_needs: 0 | 1;
  debtor: 0 | 1;
  tuition_fees_up_to_date: 0 | 1;
  gender: 0 | 1;
  scholarship_holder: 0 | 1;
  age_at_enrollment: number;
  international: 0 | 1;
  cu_1st_sem_credited: number;
  cu_1st_sem_enrolled: number;
  cu_1st_sem_evaluations: number;
  cu_1st_sem_approved: number;
  cu_1st_sem_grade: number;
  cu_1st_sem_without_evaluations: number;
  cu_2nd_sem_credited: number;
  cu_2nd_sem_enrolled: number;
  cu_2nd_sem_evaluations: number;
  cu_2nd_sem_approved: number;
  cu_2nd_sem_grade: number;
  cu_2nd_sem_without_evaluations: number;
  unemployment_rate: number;
  inflation_rate: number;
  gdp: number;
}

export interface DropoutPredictionResponse {
  model: "mlp" | "tabular_resnet";
  predicted_class: 0 | 1;
  predicted_label: "Not Dropout" | "Dropout";
  dropout_probability: number;
  not_dropout_probability: number;
  threshold: number;
}

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export async function predictDropout(
  model: "mlp" | "tabular-resnet",
  payload: StudentFeaturesPayload
): Promise<DropoutPredictionResponse> {
  const res = await fetch(`${API_BASE_URL}/predict/${model}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Prediction failed (${res.status}): ${errText}`);
  }

  return res.json();
}
```
