"""API key -> tenant -> cache salt.
A tenant is whoever owns a key (a person, a team, an app). Every tenant gets a secret random cache salt, so two
tenants never share K/V blocks and cannot find out by timing what the other one asked (architecture_docs/prefix_caching.md).
The salt is made anew at every start and never leaves the server: the KV cache does not outlive the process either."""
import hmac
import ipaddress
import secrets
from dataclasses import dataclass
from typing import Optional
from engine.config import read_env_file

SALT_BYTES = 16


@dataclass(frozen=True)
class Tenant:
    name: str
    cache_salt: Optional[str]


LOCAL_TENANT = Tenant("local", cache_salt=None)     # no keys file: one user, on this computer


class ApiKeys:
    def __init__(self, key_of_tenant):
        """key_of_tenant: {tenant name: API key}"""
        if not key_of_tenant or not all(key_of_tenant.values()):
            raise ValueError("the API keys file needs at least one line tenant=key, and no empty key")
        if len(set(key_of_tenant.values())) < len(key_of_tenant):
            raise ValueError("two tenants have the same API key")
        self.key_and_tenant = [(key.encode(), Tenant(name, secrets.token_hex(SALT_BYTES)))
                               for name, key in key_of_tenant.items()]

    def tenant_of_api_key(self, api_key):
        """The Tenant, or None for a wrong key. compare_digest takes the same time wherever the first wrong
        character is, so a key cannot be guessed letter by letter by measuring time."""
        found = None
        for key, tenant in self.key_and_tenant:
            if hmac.compare_digest(key, api_key.encode()):
                found = tenant
        return found


def load_api_keys(path):
    """path: a file with one tenant=key per line (# starts a comment), or None = no keys (returns None)."""
    return None if path is None else ApiKeys(read_env_file(path))


def check_host_is_safe(host, api_keys):
    """Without keys anybody who can connect can use the engine, so only this computer may connect."""
    if api_keys is None and not _is_this_computer(host):
        raise ValueError(f"MINI_ENGINE_HOST={host} lets other computers connect: "
                         f"set MINI_ENGINE_API_KEYS_FILE, or use 127.0.0.1")


def _is_this_computer(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
