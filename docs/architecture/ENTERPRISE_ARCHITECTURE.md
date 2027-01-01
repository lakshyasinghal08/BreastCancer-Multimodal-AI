# MammoSense Enterprise Hospital SaaS Architecture

## 1. Overview & Design Principles
MammoSense extends the verified 7-modality breast cancer AI engine into a multi-tenant, hospital-grade SaaS Clinical Decision Support System while keeping all ML models, checkpoints, inference mathematics, and research datasets untouched.

```text
Platform (Super Admin)
 └── Organizations (Hospital A, Hospital B, Research Institute C)
      ├── Departments (Radiology, Oncology, Pathology, Research)
      ├── Healthcare Staff (Org Admin, Doctors, Radiologists, Researchers, Nurses, Demo Users)
      ├── Patients (Scoped by organization_id, department_id, assigned_doctor_id)
      │    └── Clinical Cases (7-stage lifecycle + CaseAssignments)
      │         ├── Diagnostic Reports (Live PyTorch predictions + PDF exports)
      │         ├── Structured Clinical Notes (clinical | radiology | research | review, versioned)
      │         ├── Organization-Private Comments (@mentions -> Notifications)
      │         └── Chronological Case Timeline (audit/event ledger)
      └── Enterprise Audit Logs (organization-scoped immutable trail)
```

---

## 2. Healthcare Roles & Backend Permission Matrix (`permission_service.py`)

| Role | Scope | Core Capabilities | Restricted Capabilities |
|---|---|---|---|
| `super_admin` | Platform-wide | All permissions across all hospital organizations | — |
| `org_admin` / `admin` | Own Organization | Users/invites, departments, dynamic permissions, audit logs, cases, patients, AI inference | Cannot read/write other organizations (`403 TENANT_ISOLATION_VIOLATION`) |
| `doctor` | Own Org & Assigned Cases | Create patients/cases, assign cases, run AI inference, review/approve cases, add notes/comments, download PDFs | Cannot manage org users or delete other hospitals |
| `radiologist` | Own Org & Assigned Cases | Run AI inference, submit radiology notes/reviews, approve cases, collaborate, download PDFs | Cannot manage org users or alter permissions |
| `researcher` | Own Org | View anonymized validation/dataset dashboards, add research notes, run research analyses | Cannot approve clinical cases or manage hospital users |
| `nurse` | Own Org & Assigned Cases | Patient intake creation, case creation, non-diagnostic clinical notes, collaboration comments | Cannot approve diagnoses, delete orgs, or manage users |
| `demo_user` | Read-Only | View demo patients and public research validation metrics | Cannot mutate clinical workspace records |
| `guest` | Public Demo Only | Access unauthenticated sample evaluation presets | Blocked from workspace/PHI routes (`401 AUTH_REQUIRED`) |

---

## 3. Clinical Case Lifecycle & Collaboration Workflow (`workflow_service.py`)

```mermaid
flowchart LR
    NEW[NEW] --> ASSIGNED[ASSIGNED]
    ASSIGNED --> PROC[PROCESSING / AI_COMPLETED]
    PROC --> REV[UNDER_REVIEW]
    REV --> APP[APPROVED]
    APP --> ARC[ARCHIVED]
```

Every transition updates `clinical_cases.status` / `workflow_stage`, records an entry in `case_timeline_events`, triggers user `notifications` (including `@mentions`), and writes a compliant record to `enterprise_audit_logs`.

---

## 4. Database Schema Relationships (`backend/app/database/connection.py`)
- **`organizations`** 1──N **`departments`**, **`users`**, **`patients`**, **`clinical_cases`**, **`diagnostic_reports`**, **`enterprise_audit_logs`**
- **`departments`** N──M **`users`** (via **`department_members`**)
- **`clinical_cases`** 1──N **`case_assignments`**, **`clinical_notes`**, **`case_comments`**, **`case_timeline_events`**, **`diagnostic_reports`**
- **`users`** 1──N **`notifications`**
- **`role_permissions`**: `(role, permission) -> granted` persisted dynamically with seed defaults.

---

## 5. Multi-Tenant Isolation Guarantees
1. **Tenant Enforcement:** `OrganizationService.assert_org_access(actor, target_org_id)` verifies strict organization boundaries on every read/write endpoint; cross-organization requests always return HTTP `403` (`TENANT_ISOLATION_VIOLATION`).
2. **Backend-First Authorization:** Every API route executes `PermissionService.require_permission(db, actor.role, ...)` on the server; frontend navigation guards are UX-only.
3. **Immutable Audit Trail:** Login, Failed Login, Logout, User Registration/Invite, Permission Change, Organization/Department Mutation, Patient Creation/Deletion, Case Assignment/Review/Approval, AI Prediction Generation, Note/Comment Creation, and Report Download are logged with `user_id`, `organization_id`, `action`, `resource_id`, `ip_address`, and `timestamp`.
