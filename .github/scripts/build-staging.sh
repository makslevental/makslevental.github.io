#!/usr/bin/env bash
# Builds every open same-repo PR branch into <site>/staging/<branch-slug>/, with base URL
# <base>/staging/<branch-slug>, plus an index page at <site>/staging/. Staging pages get a
# `noindex` tag and no feed or sitemap, so they stay out of search engines and feed readers.
#
#   build-staging.sh <site-dir> [<base-path>]
#
# Needs gh (authenticated) and the repo's bundle. Branches are built with this checkout's
# Gemfile, so a branch can't change gems.
set -euo pipefail
site="$(cd "$1" && pwd)"
base="${2:-}"
repo_root="$(git rev-parse --show-toplevel)"
work="$(mktemp -d)"
trap 'rm -rf "$work"; git -C "$repo_root" worktree prune' EXIT

# Build future-dated posts too: a post dated today in a later time zone is still "future" on the runner.
printf 'future: true\nunpublished: true\n' > "$work/staging.yml"

mkdir -p "$site/staging"
index="$work/index.html"
: > "$index"

# Read the PR list on fd 3 so git and jekyll can't swallow it from stdin.
while IFS=$'\t' read -r -u 3 number branch title; do
    slug="${branch//\//-}"
    src="$work/src-$slug"
    out="$site/staging/$slug"
    echo "== #$number $branch -> staging/$slug"
    git fetch --quiet origin "refs/heads/$branch"
    git worktree add --quiet --detach "$src" FETCH_HEAD
    if ! JEKYLL_ENV=production bundle exec jekyll build --quiet \
            --source "$src" --destination "$out" \
            --config "$src/_config.yml,$work/staging.yml" \
            --baseurl "$base/staging/$slug"; then
        echo "::warning::staging build failed for $branch (#$number)"
        rm -rf "$out"
        continue
    fi
    rm -f "$out/feed.xml" "$out/sitemap.xml" "$out/robots.txt"
    find "$out" -name '*.html' -exec perl -0pi -e \
        's|<head>|<head>\n  <meta name="robots" content="noindex, nofollow">|' {} +
    title_html="$(printf '%s' "$title" | sed 's/&/\&amp;/g; s/</\&lt;/g; s/>/\&gt;/g')"
    printf '  <li><a href="%s/staging/%s/">%s</a> (#%s, <code>%s</code>)</li>\n' \
        "$base" "$slug" "$title_html" "$number" "$branch" >> "$index"
done 3< <(gh pr list --state open --limit 100 \
    --json number,title,headRefName,isCrossRepository \
    --jq '.[] | select(.isCrossRepository | not) | [.number, .headRefName, .title] | @tsv')

{
    printf '<!DOCTYPE html>\n<html lang="en">\n<head>\n'
    printf '  <meta charset="utf-8">\n  <meta name="robots" content="noindex, nofollow">\n'
    printf '  <title>Staging</title>\n</head>\n<body>\n<h1>Staging builds of open PRs</h1>\n<ul>\n'
    cat "$index"
    printf '</ul>\n</body>\n</html>\n'
} > "$site/staging/index.html"
