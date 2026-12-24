---
description: Upgrade a dependency, and change the code that it breaks
argument-hint: "<package> [version]"
---
Upgrade the dependency $1 to ${2:-the newest version}. Find out what has changed since our version, and change our code where it needs that. Call check_dependencies and run the tests. Then sum up what you did.
