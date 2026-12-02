import { useEffect, useRef } from "react";

/** An in-app confirmation (a modal <dialog>: focus stays inside, Esc and the backdrop cancel). */
export default function ConfirmDialog({ open, title, message, confirmLabel, busy, error, onConfirm, onCancel }) {
  const ref = useRef(null);
  const cancelRef = useRef(null);

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
      cancelRef.current?.focus(); // the safe choice has focus, so Enter never deletes by accident
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  const cancel = () => { if (!busy) onCancel(); };

  return (
    <dialog
      ref={ref}
      className="confirm-dialog"
      aria-labelledby="confirm-title"
      aria-describedby="confirm-message"
      onCancel={(event) => { event.preventDefault(); cancel(); }}
      onClick={(event) => { if (event.target === ref.current) cancel(); }}
    >
      <div className="confirm-body">
        <h2 id="confirm-title">{title}</h2>
        <p id="confirm-message">{message}</p>
        {error && <p className="error-line">{error}</p>}
        <div className="confirm-actions">
          <button ref={cancelRef} className="btn-ghost" onClick={cancel} disabled={busy}>Cancel</button>
          <button className="btn-danger" onClick={onConfirm} disabled={busy}>
            {busy ? "Deleting…" : confirmLabel}
          </button>
        </div>
      </div>
    </dialog>
  );
}
