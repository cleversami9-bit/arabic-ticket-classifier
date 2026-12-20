# Arabic Support-Ticket Classifier

Sorts a short Arabic support message into one of four queues: `فواتير` (billing),
`استفسار` (question), `دعم فني` (technical), `شكوى` (complaint).

The model is deliberately boring: TF-IDF plus logistic regression. The part
worth talking about is the evaluation. A held-out split, a full classification
report, a confusion matrix printed as a table, and 5-fold cross-validation, so
the number is not one lucky split.

## Run it

```bash
pip install -r requirements.txt
python train.py
python predict.py "الاشتراك اتجدد من غير ما اوافق"
```

## Why normalise first

Users write `إ/أ/ا` interchangeably, drop hamza, and use `ة` and `ه` for the same
sound. Normalising both the training text and the incoming message stops one word
becoming two different features.

## Read the confusion matrix, not the headline

The interesting errors are `شكوى` against `دعم فني`: a complaint usually
describes a technical problem, so the wording overlaps and the model has to lean
on a few words like `سيء` or `محدش رد`.

## Limits, stated plainly

- The sample data is synthetic: 48 short messages I wrote, four classes. Enough
  to show the pipeline and the evaluation, not enough to ship.
- TF-IDF cannot generalise to unseen wording; the same complaint in new words
  will miss.
- No handling of mixed Arabic/English, no code-switching, no class imbalance.

## Next steps

1. Replace synthetic data with a few hundred real tickets and re-run the eval.
2. Compare against a fastText or sentence-embedding model on the same split.
3. Serve it behind FastAPI and return the label with its confidence.
