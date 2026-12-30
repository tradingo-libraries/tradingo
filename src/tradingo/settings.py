"""Module for handling environment variables"""

import dataclasses
import json
import os
import pathlib
import types
import typing
import warnings
from importlib import import_module
from typing import Any, MutableMapping, Optional, Self

import jinja2
import pandas as pd
import yaml
from jinja2 import Environment, select_autoescape

from tradingo import templates

env = Environment(autoescape=select_autoescape())


class EnvProviderError(Exception):
    """"""


def getbool_(val: str | int | bool) -> bool:
    if isinstance(val, (int, bool)):
        return bool(val)
    if val.lower() in {"true", "yes", "1"}:
        return True
    if val.lower() in {"false", "no", "0"}:
        return False
    raise ValueError(val)


def get_cls(
    cls: Any,
) -> Any:
    if isinstance(cls, str):
        module, name = cls.rsplit(".", maxsplit=1)
        cls = getattr(import_module(module), name)

    origin = typing.get_origin(cls)
    if origin is typing.Union or origin is types.UnionType:
        args = typing.get_args(cls)
        non_none = [a for a in args if a is not type(None)]
        if len(args) != 2 or len(non_none) != 1:
            raise EnvProviderError(
                f"Unhandled union type '{cls}': only Optional[...] unions are supported"
            )
        return get_cls(non_none[0])

    if cls is int:
        return int
    if cls is float:
        return float
    if cls is bool:
        return getbool_
    if cls is str:
        return str
    if cls is pd.Timestamp:
        return cls
    if cls is pathlib.Path:
        return cls
    if isinstance(cls, type) and issubclass(cls, EnvProvider):
        return cls

    if isinstance(cls(), typing.Mapping):
        return (
            cls,
            get_cls(typing.get_args(cls)[0]),
            get_cls(typing.get_args(cls)[1]),
        )
    if isinstance(cls(), typing.Iterable):
        return (
            cls,
            get_cls(typing.get_args(cls)[0]),
        )

    raise EnvProviderError(f"Unhandled type '{cls}'")


def _read_dict(cls: Any, val: Any) -> Any | None:
    containercls, _, _ = cls
    if isinstance(val, str):
        return containercls(json.loads(val))
    elif isinstance(val, typing.Mapping):
        return val
    else:
        raise EnvProviderError(f"Cannot read mapping '{cls}': '{val}'")


def type_shed(
    field: dataclasses.Field[Any],
    val: Any,
    prefix: str,
    env: MutableMapping[str, Any],
) -> Any:
    cls = get_cls(field.type)

    if isinstance(cls, tuple):
        if len(cls) == 2:
            containercls, vcls = cls
            if isinstance(val, str):
                if isinstance(vcls, tuple):
                    return containercls(
                        _read_dict((vcls[0], *typing.get_args(vcls[0])), v.strip())
                        for v in val.split(";")
                    )
                return containercls(vcls(v) for v in val.split(";"))
            return containercls(val)
        if len(cls) == 3:
            return _read_dict(cls, val)

    if isinstance(cls, type) and issubclass(cls, EnvProvider):
        if isinstance(val, dict):
            return cls(**val, app_prefix=f"{prefix}{field.name}__")
        return cls.from_env(
            app_prefix=f"{prefix}{field.name}_",
            env=env,
        )

    if callable(cls):
        return cls(val)

    raise EnvProviderError(f"Unhandled type {cls} in config")


@dataclasses.dataclass
class EnvProvider:
    app_prefix: Optional[str]

    @classmethod
    def _resolve_args(
        cls,
        env: MutableMapping[str, str],
        app_prefix: str,
        raise_unused: bool = False,
    ) -> Any:
        out = {}
        for k, v in env.items():
            if not (k.lower().startswith(app_prefix)):
                continue
            k_ = k.lower().replace(app_prefix, "")
            k__ = k_.split("__")[0] if "__" in k_ else k_
            try:
                field = cls.__dataclass_fields__[k__]
            except KeyError:
                if raise_unused:
                    raise EnvProviderError(
                        f"Unused config field '{k__}' with value '{v}' for prefix {app_prefix}"
                    )
                else:
                    warnings.warn(
                        f"Unused config field '{k__}' with value '{v}' for prefix {app_prefix}"
                    )
                continue
            v_ = type_shed(
                field,
                v,
                app_prefix,
                env,
            )
            out[k__] = v_

        return out

    def to_env(self, env: MutableMapping[str, Any] | None = None) -> Self:
        env = env if isinstance(env, dict) else os.environ
        for k, v in self.__dict__.items():
            if k == "app_prefix":
                continue
            if isinstance(v, EnvProvider):
                v.to_env(env=env)
                continue
            if v is None:
                # str(None) would be read back as the string "None"
                env.pop(f"{self.app_prefix}{k}".upper(), None)
                continue
            env[f"{self.app_prefix}{k}".upper()] = str(v)
        return self

    def clean(self, env: MutableMapping[str, Any] | None = None) -> "EnvProvider":
        env = env if isinstance(env, dict) else os.environ
        for k, v in self.__dict__.items():
            if k == "app_prefix":
                continue
            if isinstance(v, EnvProvider):
                v.clean(env=env)
                continue
            env.pop(f"{self.app_prefix}{k}".upper(), None)
        return self

    @classmethod
    def from_env(
        cls,
        *,
        app_prefix: str | None = None,
        env: MutableMapping[str, Any] | None = None,
        override_default_env: bool = True,
        raise_unused: bool = False,
    ) -> Self:
        try:
            app_prefix = app_prefix or getattr(cls, "app_prefix")
        except AttributeError as ex:
            raise EnvProviderError(
                "app_prefix must be passed or set on the config object"
            ) from ex

        assert isinstance(app_prefix, str)

        app_prefix = (app_prefix + "_").lower()

        env = env or dict(os.environ)

        resolved_args = cls._resolve_args(env, app_prefix, raise_unused=raise_unused)

        default_env = cls._resolve_args(os.environ, app_prefix)

        if override_default_env:
            resolved_args.update(
                (k, v) for k, v in default_env.items() if k in resolved_args
            )

        resolved_args["app_prefix"] = app_prefix

        try:
            return cls(**resolved_args)
        except TypeError as ex:
            if "missing" in ex.args[0]:
                raise EnvProviderError(
                    f"Missing settings:{ex.args[0].split(':')[-1]} for {app_prefix}"
                ) from ex

            if "unexpected" in ex.args[0]:
                raise EnvProviderError(
                    f"Unknown settings:{ex.args[0].split('argument')[-1]}"
                ) from ex
            raise ex

    @classmethod
    def from_file(
        cls: type["EnvProvider"], variables: str | pathlib.Path
    ) -> "EnvProvider":
        variables = pathlib.Path(variables)
        rendered = jinja2.Template(variables.read_text()).render(**os.environ)
        if variables.suffix == ".json":
            return cls.from_env(env=json.loads(rendered))
        if variables.suffix == ".yaml":
            return cls.from_env(env=yaml.safe_load(rendered))
        raise ValueError(variables.suffix)


@dataclasses.dataclass
class IGTradingConfig(EnvProvider):
    """IG Trading configuration"""

    password: str
    username: str
    api_key: str
    acc_type: str
    acc_number: str | None = None
    app_prefix = "IG_SERVICE"

    @classmethod
    def for_profile(
        cls,
        profile: str = "demo",
        env: MutableMapping[str, Any] | None = None,
    ) -> "IGTradingConfig":
        """Credentials for a named IG profile.

        * A login profile holds the credentials: the default ``demo`` is the
          ``IG_SERVICE_*`` variables; any other ``<name>`` reads ``IG_<NAME>_*``,
          e.g. ``IG_PROD_USERNAME``.
        * An account profile, ``<account>_demo`` or ``<account>_prod``, is one
          account of that login: it reuses the login's credentials and only adds
          ``IG_<ACCOUNT>_<LOGIN>_ACC_NUMBER``, e.g. ``cfd_prod`` is ``IG_PROD_*``
          plus ``IG_CFD_PROD_ACC_NUMBER``. The account number is required: without
          it the session would be on the login's default account.
        """
        login = ig_login_profile(profile)
        config = cls.from_env(app_prefix=ig_profile_prefix(login), env=env)
        prefix = ig_profile_prefix(profile)
        if prefix == ig_profile_prefix(login):
            return config

        key = f"{prefix}_ACC_NUMBER"
        acc_number = str((os.environ if env is None else env).get(key) or "").strip()
        if not acc_number:
            raise EnvProviderError(
                f"Missing {key}: IG profile '{profile}' must name its account"
            )
        return dataclasses.replace(
            config, acc_number=acc_number, app_prefix=f"{prefix}_".lower()
        )


DEFAULT_IG_PROFILE = "demo"
IG_LOGIN_PROFILES = (DEFAULT_IG_PROFILE, "prod")


def ig_login_profile(profile: str) -> str:
    """Profile whose credentials ``profile`` logs in with: cfd_prod -> prod."""
    profile = profile.strip().lower()
    account, _, login = profile.rpartition("_")
    return login if account and login in IG_LOGIN_PROFILES else profile


def ig_profile_prefix(profile: str) -> str:
    """Environment prefix of an IG credential profile: demo -> IG_SERVICE."""
    profile = profile.strip().lower()
    if not profile:
        raise ValueError("IG profile must not be empty")
    if profile == DEFAULT_IG_PROFILE:
        return "IG_SERVICE"
    if profile == "service":
        raise ValueError("'service' is the demo profile's prefix; use 'demo'")
    return f"IG_{profile.upper()}"


@dataclasses.dataclass
class IBTradingConfig(EnvProvider):
    """IB Trading configuration"""

    port: int
    host: str
    account: str
    client_id: int = 1
    timeout: int = 4
    app_prefix = "IB_SERVICE"


@dataclasses.dataclass
class TradingoConfig(EnvProvider):
    """Tradingo configuration"""

    config_home: pathlib.Path
    arctic_uri: str
    templates: pathlib.Path = pathlib.Path(templates.__file__).parent
    include_instruments: bool = False

    celery_result_backend: str = "redis://:@localhost:6379/1"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_queue: str = "tradingo"
    execution_plan_redis_url: str = ""
    app_prefix = "TP"


@dataclasses.dataclass
class SMTPConfig(EnvProvider):
    """SMTP server configuration"""

    server_uri: str
    port: int
    username: str
    password: str
    app_prefix = "SMTP"
