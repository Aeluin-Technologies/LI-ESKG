-- Install once in a dedicated database with a trusted search path.
CREATE TABLE li_gate (
    singleton boolean PRIMARY KEY CHECK (singleton),
    ticket bigint NOT NULL CHECK (ticket >= 0),
    enabled boolean NOT NULL
);
INSERT INTO li_gate VALUES (true, 0, true);

CREATE TABLE li_approval (
    scope bytea NOT NULL,
    operation text NOT NULL,
    request bytea NOT NULL,
    proposal bytea NOT NULL,
    generation bigint NOT NULL UNIQUE,
    PRIMARY KEY (scope, operation)
);
CREATE TABLE li_effect (
    scope bytea NOT NULL,
    operation text NOT NULL,
    payload bytea NOT NULL,
    PRIMARY KEY (scope, operation),
    FOREIGN KEY (scope, operation) REFERENCES li_approval
);
CREATE TABLE li_visible (
    scope bytea PRIMARY KEY,
    operation text NOT NULL,
    generation bigint NOT NULL,
    payload bytea NOT NULL,
    FOREIGN KEY (scope, operation) REFERENCES li_effect
);
REVOKE ALL ON li_approval, li_effect, li_visible, li_gate FROM PUBLIC;
