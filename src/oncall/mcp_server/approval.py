import hashlib
import hmac

from oncall.core.constants import ENCODING

SEPARATOR = "|"


class ApprovalSigner:
    def __init__(self, secret: str) -> None:
        self._secret = secret.encode(ENCODING)

    def sign(self, incident_id: str, service: str, to_version: str) -> str:
        message = SEPARATOR.join((incident_id, service, to_version)).encode(ENCODING)
        return hmac.new(self._secret, message, hashlib.sha256).hexdigest()

    def verify(self, token: str, incident_id: str, service: str, to_version: str) -> bool:
        if not self._secret:
            return False
        return hmac.compare_digest(
            token.encode(ENCODING), self.sign(incident_id, service, to_version).encode(ENCODING)
        )
