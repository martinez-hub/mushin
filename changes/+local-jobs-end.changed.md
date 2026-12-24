`run(launcher="submitit_local")` sees that a local job has ended within 0.05 seconds. It looked once a second before, so each round of jobs could cost up to a second more than its cells took.
