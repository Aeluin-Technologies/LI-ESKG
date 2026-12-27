# PostgreSQL host for reviewed replacements

This optional host implements the [bridge lease](../splink/PROFILES.md)
for a single writable PostgreSQL primary. Its database **is** the publication
destination. No external graph callback follows the database commit. It uses
psycopg 3.2.10 in the [qualification](../../qualification/spicedb/publication.py).
Neither the LI wheel nor the native library requires PostgreSQL.

## Host contract

1. Have the schema owner install [schema.sql](schema.sql) once in a
   dedicated database. Restrict connectivity and the search path to
   trusted roles. Only the host may read proposals. Keep end users out
   of all four tables. Use an application role without DDL, delete,
   truncate, approval update or effect update rights. Grant SELECT on
   the four tables, INSERT on approvals, effects and visible timelines,
   UPDATE on visible timelines and the gate ticket. Only the cooperating
   policy writer also needs to update the gate's enabled flag. Protect
   backups and WAL at least as strongly as the private journal.
2. Construct a Publisher with a factory for **new**, dedicated, autocommit
   connections. Use transport authentication, bounded connection time and
   synchronous durable commits. No transaction pooling, automatic retries
   on another backend, fail-open reads or advisory unlocks. The lease
   closes the connection. A single exclusive advisory lock serializes all
   participating sessions, including different tenants. This intentionally
   sacrifices throughput. The database statement timeout is 15 seconds.
3. Bind a nonempty host purpose. The authorize callback must authenticate
   the frozen plan, purpose, actor and right to recover its entire history
   before any private read. The policy context receives the exact private
   approval bytes or None. It supplies fresh checks for the four rights,
   all dependencies, approved extraction and every slice in the complete
   replacement. Its own replace callback is unused. Restrict reads of
   visible state with the same authority, including after revocation.
   The public fixture's predetermined single-slice policy is test-only.
4. Call resolve or resume while retaining exclusive ownership of the
   corresponding rollback-protected SQLite journal. Changing the policy
   epoch, projection, review, model or definition needs a new operation.
   An approval is scoped by profile, tenant, issuer, view, purpose,
   question and operation. It commits to the complete bridge request and
   the exact reviewed UTF-8 bytes before the independent journal commit.
   An interrupted request can leave an orphan approval. Resume needs the
   committed journal too. Retry the identical request or reconcile by hand
   under the gate. Never reconstruct an approval from SQLite.
5. The host checks a monotonically increasing ticket and backend ID, then
   locks the gate row in the same transaction that inserts the immutable
   effect and replaces the whole visible timeline. An identical retry checks
   the stored bytes. Only the most recently approved operation may deliver,
   even if a newer approval has no journal commit yet. A receipt can be lost
   independently. Retry under a fresh lease. An unconfirmed write is never
   evidence that no effect occurred.
6. Serialize every policy change through revoke on a new connection.
   The callback must return only after confirmation and raise on ambiguity.
   The gate closes durably before the authority write. After interruption
   keep the gate closed, quiesce writers, reconcile the authority and
   outstanding requests under the same advisory lock, invalidate stale
   authorizations and advance the ticket before an operator reopens it.
   No automatic recovery assumes the outcome of an in-flight authority write.

The failure tests use real separate PostgreSQL sessions, a local SpiceDB
server and a private Unix socket on a BuildBuddy worker. They do not cover
split brain, failover, machines losing power, uncooperative authority writers,
a replicated SQLite service or atomicity across arbitrary external systems.
Loss of the database session invalidates delivery and the final return check.
The host remains responsible for protecting private work already in progress,
including in-memory computations and the separate local journal.
