The resilience and agent guides say that a resume does not see a new value of a
command-line option or environment variable that the task reads through a global
(`ARGS = parser.parse_args()`): it reuses the earlier cells without a warning.
Pass such a value to `run()` as an argument of the task, which is compared.
