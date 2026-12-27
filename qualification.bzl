"""Run locked workspace qualification in a remote Linux toolchain."""

def _qualify(ctx):
    runner = ctx.actions.declare_file(ctx.label.name)
    ctx.actions.symlink(output = runner, target_file = ctx.file.runner, is_executable = True)
    return [DefaultInfo(executable = runner, runfiles = ctx.runfiles(files = ctx.files.inputs + [ctx.file.runner]))]

qualification_test = rule(
    implementation = _qualify,
    test = True,
    attrs = {
        "runner": attr.label(allow_single_file = True, mandatory = True),
        "inputs": attr.label_list(allow_files = True, mandatory = True),
    },
)
