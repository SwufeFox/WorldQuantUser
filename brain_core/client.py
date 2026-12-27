"""Stateful BrainClient context-manager facade over BRAIN API operations."""

from __future__ import annotations

from . import alphas, auth, catalog, simulations
from .errors import AuthError


class BrainClient:
    """Ergonomic, session-managed Python facade for WorldQuant BRAIN.

    Lazily loads the account-bound session cache on first network access and
    automatically refreshes once if BRAIN rejects an expired session cookie.
    Offline calls such as ``simulate(..., dry_run=True)`` never touch the network.
    """

    def __init__(self, session=None, *, cache_path=None, use_cache=True, refresh=False):
        self._session = session
        self._external_session = session is not None
        self._cache_path = cache_path
        self._use_cache = use_cache
        self._refresh = refresh

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        self.close()
        return False

    def close(self):
        if self._session is not None and not self._external_session:
            close_fn = getattr(self._session, "close", None)
            if callable(close_fn):
                close_fn()
            self._session = None

    @property
    def session(self):
        if self._session is None:
            self._session = auth.load_session(
                cache_path=self._cache_path,
                use_cache=self._use_cache,
                refresh=self._refresh,
            )
            self._refresh = False
        return self._session

    def _call(self, fn, *args, **kwargs):
        retried = False
        while True:
            try:
                return fn(self.session, *args, **kwargs)
            except AuthError as exc:
                if retried or self._external_session or exc.code != "AUTH_FAILED":
                    raise
                retried = True
                self._session = auth.load_session(
                    cache_path=self._cache_path, use_cache=False, refresh=True
                )

    def _catalog_access(self):
        if self._external_session:
            return self._session
        return catalog.CatalogAccess(auth.configured_username(), lambda work: self._call(work))

    # --- Account & session ---
    def profile(self, *, deadline=None):
        return self._call(auth.fetch_user_profile, deadline=deadline)

    def competitions(self, *, mine=True, competition_id=None, deadline=None):
        return self._call(
            auth.fetch_competitions, mine=mine, competition_id=competition_id, deadline=deadline
        )

    def consultant(self, *, deadline=None):
        return self._call(auth.fetch_consultant_summary, deadline=deadline)

    def pyramid_multipliers(self, *, deadline=None):
        return self._call(auth.fetch_pyramid_multipliers, deadline=deadline)

    def pyramid_alphas(self, *, start_date=None, end_date=None, deadline=None):
        return self._call(
            auth.fetch_pyramid_alphas, start_date=start_date, end_date=end_date, deadline=deadline
        )

    def activities_diversity(self, *, grouping="region,delay,dataCategory", deadline=None):
        return self._call(auth.fetch_activities_diversity, grouping=grouping, deadline=deadline)

    def logout(self, *, remote=False):
        result = auth.logout_session(
            self._session, cache_path=self._cache_path, remote=remote
        )
        self.close()
        return result

    # --- Catalog ---
    def datasets(self, **kwargs):
        return catalog.get_datasets(self._catalog_access(), **kwargs)

    def dataset(self, dataset_id, **kwargs):
        return catalog.get_dataset(self._catalog_access(), dataset_id, **kwargs)

    def fields(self, dataset_id="", **kwargs):
        return catalog.get_datafields(self._catalog_access(), dataset_id=dataset_id, **kwargs)

    def field(self, field_id, **kwargs):
        return catalog.get_datafield(self._catalog_access(), field_id, **kwargs)

    def operators(self, search="", group="", **kwargs):
        return self._call(catalog.fetch_operators, search=search, group=group, **kwargs)

    def operator_doc(self, name, **kwargs):
        return self._call(catalog.fetch_operator_doc, name, **kwargs)

    def categories(self, **kwargs):
        return catalog.fetch_data_categories(self._catalog_access(), **kwargs)

    # --- Simulation ---
    def simulate(self, expressions, settings=None, *, mode=None, dry_run=False, **kwargs):
        items = [expressions] if isinstance(expressions, (str, dict)) else list(expressions)
        merged = dict(settings or {})
        if mode is not None:
            merged["simulationMode"] = str(mode).upper()
        resolved = simulations.resolve_settings(merged)
        if dry_run:
            return simulations.simulate_alphas(None, items, resolved, dry_run=True, **kwargs)
        return self._call(simulations.simulate_alphas, items, resolved, dry_run=False, **kwargs)

    def simulate_one(self, expression, settings=None, *, mode=None, dry_run=False, **kwargs):
        rows = self.simulate([expression], settings=settings, mode=mode, dry_run=dry_run, **kwargs)
        return rows[0] if rows else None

    def cancel_simulation(self, reference, *, deadline=None):
        return self._call(simulations.cancel_simulation, reference, deadline=deadline)

    # --- Alphas & correlations ---
    def alphas(self, **kwargs):
        return self._call(alphas.list_alphas, **kwargs)

    def alpha(self, alpha_id, **kwargs):
        return self._call(alphas.fetch_alpha_metrics, alpha_id, **kwargs)

    def pnl(self, alpha_id, **kwargs):
        return self._call(alphas.fetch_daily_pnl, alpha_id, **kwargs)

    def pnls(self, alpha_ids, **kwargs):
        """Batch-load daily PnL series for multiple alphas with bounded concurrency."""
        return self._call(alphas.fetch_daily_pnls, alpha_ids, **kwargs)

    def recordsets(self, alpha_id, names=(), **kwargs):
        return self._call(alphas.fetch_alpha_recordsets, alpha_id, names=names, **kwargs)

    def performance(self, alpha_id, **kwargs):
        return self._call(alphas.fetch_merged_performance, alpha_id, **kwargs)

    def check(self, alpha_id, **kwargs):
        return self._call(alphas.fetch_alpha_checks, alpha_id, **kwargs)

    def self_corr(self, alpha_id, **kwargs):
        return self._call(alphas.fetch_self_correlation, alpha_id, **kwargs)

    def prod_corr(self, alpha_id, **kwargs):
        return self._call(alphas.fetch_prod_correlation, alpha_id, **kwargs)

    def pp_corr(self, alpha_id, **kwargs):
        return self._call(alphas.fetch_power_pool_correlation, alpha_id, **kwargs)

    def describe(self, alpha_id, **kwargs):
        return self._call(alphas.set_alpha_metadata, alpha_id, **kwargs)

    def submit(self, alpha_id, confirm=False, **kwargs):
        return self._call(alphas.submit_alpha, alpha_id, confirm=confirm, **kwargs)
