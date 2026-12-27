export const MAX_IMAGE_BYTES = 25 * 1024 * 1024;
export const MAX_TABULAR_BYTES = 2 * 1024 * 1024;
export const ALLOWED_IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"];

export function validateClientImageFile(file: File): string | null {
  if (file.size <= 0) {
    return `${file.name} is empty (0 bytes).`;
  }
  if (file.size > MAX_IMAGE_BYTES) {
    return `${file.name} exceeds the 25 MB limit.`;
  }
  const dotIdx = file.name.lastIndexOf(".");
  const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : "";
  if (ext && !ALLOWED_IMAGE_EXTENSIONS.includes(ext)) {
    return `Unsupported extension "${ext}". Allowed: ${ALLOWED_IMAGE_EXTENSIONS.join(", ")}.`;
  }
  return null;
}

export function validateClientTabularText(label: string, text: string): string | null {
  const trimmed = text.trim();
  if (!trimmed) return null;
  if (new Blob([trimmed]).size > MAX_TABULAR_BYTES) {
    return `${label} input exceeds the 2 MB size cap.`;
  }
  if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
    try {
      const parsed = JSON.parse(trimmed);
      if (parsed === null || typeof parsed !== "object") {
        return `${label} JSON must be an object or non-empty array of row objects.`;
      }
      if (Array.isArray(parsed) && parsed.length === 0) {
        return `${label} JSON array contains zero rows.`;
      }
      if (!Array.isArray(parsed) && Object.keys(parsed).length === 0) {
        return `${label} JSON object cannot be empty.`;
      }
    } catch {
      return `${label} contains invalid JSON syntax.`;
    }
  } else {
    const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (lines.length < 2) {
      return `${label} CSV must contain both a header row and at least one patient data row.`;
    }
  }
  return null;
}

export function formatModalityLabel(key: string): string {
  const labels: Record<string, string> = {
    mammography: "Mammography",
    ultrasound: "Ultrasound",
    histopathology: "Histopathology",
    mri: "Breast MRI",
    clinical: "Clinical (WBCD)",
    ehr: "EHR Record",
    rna_cnv: "Genomic RNA_CNV",
  };
  return labels[key] ?? key;
}
