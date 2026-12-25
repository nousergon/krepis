"""Scheduled probes and the spend export for a krepis router deployment.

Four command-line components, each run by the operator's scheduler with one
``--config`` file (:class:`~krepis.router_probes.settings.RouterProbeSettings`):

* :mod:`krepis.router_probes.funded_depth` sends one ``max_tokens=1`` call to
  every entry the router offers or the registry declares active here, and
  reports which can serve and how deep each group is.
* :mod:`krepis.router_probes.model_versions` compares the version that each keyword
  runs with the public model list, inside the model probe's daily run.
* :mod:`krepis.router_probes.model_probe_host` runs :mod:`krepis.model_probe`
  on a host, including subscription lanes that must run under their own
  identity, and stores one row per model.
* :mod:`krepis.router_probes.spend_export` writes the router's spend and key
  metadata to a runtime-neutral artifact and grades the day's real traffic.
* :mod:`krepis.router_probes.declared_routes` asks once a week for what the
  registry declares and no other probe asks: forced tool calls, structured
  outputs, and a group's direct route when the router fails.

Every CLI exits 0 when the run measured everything it was given and found
nothing, 3 when it measured everything and has a finding, and 2 when it could
not measure all of its input, whatever else it found; that run's check is
``error``. Stored and published diagnostics are reason codes, exception class
names, HTTP status and SQLSTATE, never a provider body or exception text. No host, bucket, parameter or account appears
here: those are fields of the settings file.
"""
