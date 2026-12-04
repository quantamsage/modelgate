# modelgate

A validation gate for credit-risk classification models. It checks a trained model's
performance, data drift, explanations and behaviour under economic stress against
acceptance criteria written in YAML, and fails a CI job when a criterion is not met.

> **All data in this repository is synthetic.** Portfolios come from a generator for
> a fictional lender, *Kestrel Lending*. No real customer, lender or economic data is
> used, and no result here is a claim about any real model.

Status: under construction. The data generator is in place; metrics, drift checks,
explanations, stress tests and the gate follow.
