// The resource is the entire sealed view, including negative reads.
permit (
    principal == User::"reviewer",
    action in [Action::"read", Action::"contribute", Action::"influence", Action::"materialize"],
    resource == View::"tenantA-v1"
);
