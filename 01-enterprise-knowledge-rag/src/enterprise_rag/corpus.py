from __future__ import annotations

from ai_shared import Document


def load_sample_enterprise_corpus() -> list[Document]:
    """Curated enterprise engineering corpus (runbooks, RFCs, security policies, postmortems)."""
    return [
        Document(
            id="runbook-payments-rollback",
            title="Payments Service Rollback Runbook",
            source="runbooks/payments-rollback.md",
            metadata={"team": "payments", "severity": "sev1"},
            content=(
                "# Payments Service Rollback\n\n"
                "When checkout error code ERR_PAY_502 exceeds 2% for 5 consecutive minutes, execute an "
                "immediate canary rollback to the previous stable container image tag.\n\n"
                "## Procedure\n\n"
                "Run `kubectl rollout undo deployment/payments-api -n prod-payments` and verify that "
                "p95 checkout latency drops below 450ms. Confirm payment gateway webhook retries drain "
                "within 10 minutes before closing the incident."
            ),
        ),
        Document(
            id="rfc-014-pg-pool",
            title="RFC-014 PostgreSQL Connection Pooling",
            source="rfcs/rfc-014-pg-pool.md",
            metadata={"team": "platform", "status": "accepted"},
            content=(
                "# RFC-014 PostgreSQL Connection Pooling\n\n"
                "All stateless microservices must connect to production PostgreSQL through PgBouncer "
                "using transaction pooling mode to prevent connection exhaustion during traffic spikes.\n\n"
                "## Limits\n\n"
                "Each pod is capped at 8 client connections with a 3000ms query timeout. Direct RDS "
                "connections are restricted strictly to schema migration jobs running outside peak hours."
            ),
        ),
        Document(
            id="sec-secret-rotation",
            title="Secret and API Key Rotation Policy",
            source="security/secret-rotation.md",
            metadata={"team": "security", "compliance": "soc2"},
            content=(
                "# Secret and API Key Rotation Policy\n\n"
                "Production API keys, OAuth client secrets, and database credentials must be rotated "
                "every 90 days using the automated Secrets Manager workflow.\n\n"
                "## Compromise Response\n\n"
                "If a token or credential is suspected leaked in git history or logs, revoke it within "
                "15 minutes, issue a replacement key, and notify the security on-call channel."
            ),
        ),
        Document(
            id="runbook-redis-cache",
            title="Redis Cache Stampede Mitigation",
            source="runbooks/redis-stampede.md",
            metadata={"team": "platform", "severity": "sev2"},
            content=(
                "# Redis Cache Stampede Mitigation\n\n"
                "A sudden drop in Redis cache hit rate below 65% combined with elevated CPU on read "
                "replicas usually indicates hot-key expiry or a cache invalidation storm.\n\n"
                "## Mitigation\n\n"
                "Enable TTL jitter (+/- 15%), activate single-flight request coalescing for expensive "
                "product catalog queries, and temporarily scale read replicas via HPA."
            ),
        ),
        Document(
            id="postmortem-2026-08",
            title="Postmortem 2026-08 Auth Token Outage",
            source="postmortems/2026-08-auth.md",
            metadata={"team": "identity", "severity": "sev1"},
            content=(
                "# Postmortem 2026-08 Auth Token Outage\n\n"
                "Root cause: an expired JWKS signing key cached for 24 hours caused JWT verification "
                "failures across all API gateways for 28 minutes.\n\n"
                "## Corrective Actions\n\n"
                "Reduced JWKS cache TTL to 15 minutes with automatic background refresh on unknown `kid` "
                "headers and added synthetic OAuth login alerts to detect auth regressions within 60 seconds."
            ),
        ),
        Document(
            id="policy-dr-backups",
            title="Disaster Recovery RPO and RTO Targets",
            source="policies/dr-backups.md",
            metadata={"team": "sre", "compliance": "iso27001"},
            content=(
                "# Disaster Recovery RPO and RTO Targets\n\n"
                "Tier-1 transactional databases require an RPO of 5 minutes via continuous WAL archiving "
                "and an RTO of 30 minutes across warm standby regions.\n\n"
                "## Testing\n\n"
                "Automated snapshot restore drills run every quarter in an isolated staging VPC and "
                "must pass checksum validation before SOC2 sign-off."
            ),
        ),
    ]
