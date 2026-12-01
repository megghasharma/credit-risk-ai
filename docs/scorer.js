// In-browser scoring with the deployed logistic regression.
// Mirrors src/features.py and the scaler + model pipeline in src/artifacts/model.pkl,
// using the parameters exported to dashboard_data.js. Checked against the Python
// model by docs/check_scorer_parity.py.
(function (root) {
  function round4(v) { return Math.round(v * 1e4) / 1e4; }

  function engineer(a, s) {
    var f = Object.assign({}, a);
    f.income_to_loan = a.annual_income_gbp / (a.loan_amount_gbp + 1);
    f.collateral_gap = a.collateral_coverage - a.loan_to_value;
    f.risk_composite = round4(
      (850 - a.credit_score) / 550 * 0.3
      + a.debt_to_income * 0.3
      + a.delinquencies_2y / 5 * 0.2
      + Math.min(Math.max(1 - a.collateral_coverage, 0), 1) * 0.2);
    f.purpose_enc = s.purpose_codes[a.loan_purpose];
    f.sector_enc = s.sector_codes[a.business_sector];
    if (f.purpose_enc === undefined || f.sector_enc === undefined) throw new Error('Unknown purpose or sector');
    return f;
  }

  function scoreApplication(a, s) {
    var f = engineer(a, s);
    var z = s.intercept;
    for (var i = 0; i < s.features.length; i++) {
      z += s.coef[i] * (f[s.features[i]] - s.mean[i]) / s.scale[i];
    }
    return 1 / (1 + Math.exp(-z));
  }

  root.scoreApplication = scoreApplication;
  if (typeof module !== 'undefined') module.exports = { scoreApplication: scoreApplication };
})(typeof window !== 'undefined' ? window : globalThis);
