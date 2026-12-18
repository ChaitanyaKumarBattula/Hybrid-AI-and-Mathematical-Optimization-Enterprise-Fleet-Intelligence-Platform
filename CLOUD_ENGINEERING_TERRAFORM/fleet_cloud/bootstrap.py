"""Executed once as a Kubernetes Job with the RDS-managed master secret."""
import os
from psycopg import sql
from .postgres import connect, DDL, TABLES

def main():
    with connect(os.environ["MASTER_USER"], os.environ["MASTER_PASSWORD"]) as c:
        c.execute("SELECT pg_advisory_xact_lock(497302)")
        if not c.execute("SELECT 1 FROM pg_roles WHERE rolname='fleet_runtime'").fetchone():
            c.execute(sql.SQL("CREATE ROLE fleet_runtime LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD {}").format(sql.Literal(os.environ["DB_PASSWORD"])))
        else:
            c.execute(sql.SQL("ALTER ROLE fleet_runtime PASSWORD {}").format(sql.Literal(os.environ["DB_PASSWORD"])))
        for statement in DDL:
            c.execute(statement)
        c.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
        c.execute("GRANT USAGE ON SCHEMA public TO fleet_runtime")
        c.execute(sql.SQL("GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE {} TO fleet_runtime").format(sql.SQL(", ").join(map(sql.Identifier,TABLES))))
        c.execute("GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO fleet_runtime")
    print("PostgreSQL schema and limited runtime role created")
if __name__ == "__main__":
    main()
