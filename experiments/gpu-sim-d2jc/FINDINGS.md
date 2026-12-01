# gpu-sim-d2jc: the rb66 plant certified nothing, because it failed by EXCEPTION

## What the row claimed and what it measured

`rb66_ambient_init` was verified by `test_safe_git_add.TestBulkAddIsRefused.test_it_refuses`, with a
plant that pointed the hazard fixture's `git init -b master` at `main`. Then the fixture's next
`git checkout master` raised `CalledProcessError` and **every test in the class errored** -- 11 failed,
41 `CalledProcessError` mentions, no assertion anywhere near the property. A plant whose verdict rests
on the fixture breaking proves the fixture broke; it says nothing about the rule the row names (the
vuoq rule).

## What the row is actually about

The **fixture**. A hazard repo whose branch is whatever `init.defaultBranch` says reproduces nothing on a
machine whose ambient default is `main` -- which is this machine, and which is why gpu-sim-rb66 exists.
So the test now asks the fixture that question directly, under a **hostile ambient config**
(`GIT_CONFIG_GLOBAL` containing `init.defaultBranch = main`): build the same repo the fixture builds,
then assert it has a `master`/`side` pair. A `CalledProcessError` from the fixture's own git is caught
and becomes the assertion's message, not a traceback.

## The measurement (`output.log`, derived into `metrics.json`)

    A  unmutated, whole file                                 16 passed
    B  the NEW plant (`init -q`, no explicit branch)
         bound-test assertion failures                        1     <- "assert False is True"
         failures attributable to exceptions                  0
         and the message says what broke: "the hazard fixture did not build a
         master/side pair when the ambient init.defaultBranch was 'main': ..."
    C  the PRE-FIX plant shape (`init -b main`)
         tests failed                                         11
         CalledProcessError mentions                          41    <- the fixture broke
    D  restored                                              16 passed

B is the verdict the row can now stand behind: exactly one test fails, by assertion, naming the property.
C is what it used to be: a broken fixture, which certifies nothing.

## Two incidental fixes, both caught by measuring

* The assertion message carried an absolute machine path (the fixture's temp repo) into `output.log`,
  which the artifact lint refuses; the path is now shown as `<repo>`.
* The first version of this artifact's `caseC` grep looked for `N error`, but pytest reports these as
  `failed` -- the count read empty and would have been recorded as zero. It now reads the summary line.
