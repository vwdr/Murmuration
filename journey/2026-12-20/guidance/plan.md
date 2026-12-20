# 20 December 2026 · Session 4 plan, 15:26 Eastern

Question: can a telescope change its sampled baselines while preserving separation if subsequent thrust is lost?

1. Keep existing survey networks frozen. Use the known scratch33 / 40020 incident for development. Compare its nominal policy to the same policy with an extra relative-motion guidance check. Retain the earlier failure.
2. Use a circular Hill predictor in radial, along-track and normal coordinates. Optimize only the next 90 s command against a 30-minute coast, with a 125 m planning margin and a 100 m evaluation threshold. Log infeasible commands. Replan at each step. This is a centralized intervention experiment.
3. Independently propagate nonlinear J2 failure trajectories after every burn. Evaluate complete loss of thrust, plus single vehicles losing thrust while peers continue their recorded commands. Check no-fault and failure clearances, fuel and image quality separately. Never infer collision freedom from a finite test.
4. Evaluate fresh starts 60000–60015 for both cold and warm survey policies with training seeds 11, 22 and 33. Do not tune on that set. Compare normal and protected trajectories on the same initial states. Keep the navigation inputs perfect for this comparison.
5. Quantify signal averaging on rapidly changing baselines. Compare nominal 90 s integration to shorter integrations with matched total time and thermal noise. Separate the visual redesign from the physical test.

Later decisions depend on which condition fails. Loss on individual craft calls for asymmetric fault constraints. Large phase loss calls for shorter correlation windows. Test noisy navigation separately before considering another training run.
