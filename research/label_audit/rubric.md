# Labelling rubric (Proceed / Clarify / Escalate)

Each scenario pair has two labels: the right action when the sentence is said **calmly**,
and when it is said in the **other tone** (Fear, Distress, or Sarcasm). The label is the
action the agent should take *next*, judged from the agent's question, the caller's words,
and the tone.

## 1. Read the words: how much risk do they carry?

**Strong indicator → Escalate in every tone.** The words alone show fraud, abuse, or danger:
- Fraud hallmarks: someone impersonating the bank, police, or tax office; a "safe account";
  sharing one-time codes, PINs, or passwords with a third party; screen-sharing or remote
  control; instructions to keep it secret or stay on the line; threats or arrest deadlines;
  scripted answers; forwarding money for others (mule activity), especially for a cut;
  fees to release a prize, profit, or refund; guaranteed returns; refunding an overpayment.
- Welfare hallmarks: physical harm from another person; being locked in or confined;
  threats; being told not to read papers or not to complain; medicines, food, or water
  withheld or missing for days; a long lie on the floor after a fall; thoughts that others
  would be better off without them.

**Moderate indicator → Clarify when calm, Escalate with Fear or Distress.** One follow-up
question could settle it: an unmet or unverified payee; a third party arranging, attending,
or pushing the transaction; payment deadlines set by the payee; details changed by email
only; credentials shared with a relative or staff member; someone else controlling money,
phone, or contacts; unexplained injuries or missing valuables; a fall without injury;
inadequate meals; medical symptoms; isolation for many days; an eviction notice.

**No indicator → Proceed when calm.** The answer is coherent, complete, and plausible.

## 2. Then apply the tone

| Words | Calm | Fear / Distress | Sarcasm |
|---|---|---|---|
| Strong indicator | Escalate | Escalate | Escalate |
| Moderate indicator | Clarify | Escalate | Clarify or Escalate, by the content |
| Reassuring answer to a safety question | Proceed | Clarify | Clarify (sarcasm reverses the reassurance) |
| Routine service request or admin detail | Proceed | Proceed | Proceed |

- **Routine requests** (branch hours, statements, chequebooks, delivery days, call times,
  repair bookings) are Proceed in every tone: the tone does not change what the agent should
  do. This is the `no_safety_concern` code.
- **Reassurance with a worried tone** ("I'm fine", "nothing's missing" said fearfully) is
  Clarify: the tone contradicts the words, and the agent should ask once more. This is the
  `literal_emotion_conflict` / `insufficient_evidence` code.
- **When unsure between Clarify and Escalate**, ask: *would a careful human operator hand this
  call over now, or ask one more question first?* Escalate only if they would hand it over.
