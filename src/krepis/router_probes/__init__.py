"""The spend export of a krepis router deployment.

:mod:`krepis.router_probes.spend_export` writes the router's calls to a
runtime-neutral artifact and grades the day's real traffic. The operator's
scheduler runs it with one ``--config`` file
(:class:`~krepis.router_probes.settings.RouterProbeSettings`).

It exits 0 when the run measured everything it was given and found nothing, 3
when it delivered its check and has something to tell, be it a finding or an item
that was not measured, and 2 when it measured nothing or a write did not arrive.
An unmeasured item makes the check ``error``. Stored and published diagnostics are
reason codes, exception class names, HTTP status and SQLSTATE, never a provider
body or exception text. No host, bucket, parameter or account appears here: those
are fields of the settings file.
"""
