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

escape() { sed 's/&/\&amp;/g; s/</\&lt;/g; s/>/\&gt;/g'; }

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
    # Link the posts this PR adds or changes (permalink is /:title/, so a
    # post's URL is its filename minus the date); fall back to the staged home page.
    links=""
    while read -r file; do
        name="$(basename "$file" .md)"; name="${name#[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]-}"
        [ -f "$out/$name/index.html" ] || continue
        heading="$(sed -n 's/^title: *//p' "$src/$file" | head -1 | sed 's/^["'"'"']//; s/["'"'"']$//' | escape)"
        links+="$(printf '<a href="%s/staging/%s/%s/">%s</a>' "$base" "$slug" "$name" "${heading:-$name}"), "
    done < <(gh pr view "$number" --json files --jq '.files[].path | select(startswith("_posts/"))')
    [ -n "$links" ] || links="$(printf '<a href="%s/staging/%s/">home page</a>, ' "$base" "$slug")"
    title_html="$(printf '%s' "$title" | escape)"
    printf '  <li>%s (#%s, <code>%s</code>): %s</li>\n' \
        "$title_html" "$number" "$branch" "${links%, }" >> "$index"
done 3< <(gh pr list --state open --limit 100 \
    --json number,title,headRefName,isCrossRepository \
    --jq '.[] | select(.isCrossRepository | not) | [.number, .headRefName, .title] | @tsv')

{
    printf '<!DOCTYPE html>\n<html lang="en">\n<head>\n'
    printf '  <meta charset="utf-8">\n  <meta name="robots" content="noindex, nofollow">\n'
    printf '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
    printf '  <meta name="color-scheme" content="light dark">\n'
    printf '  <title>Staging</title>\n'
    cat <<'CSS'
  <style>
    body { font: 1.0625rem/1.5 system-ui, sans-serif; max-width: 46rem; margin: 0 auto; padding: 1rem; }
    h1 { font-size: 1.5rem; }
    ul { padding-left: 1.25rem; }
    li { margin: 0 0 1rem; overflow-wrap: anywhere; }
    li a { display: inline-block; padding: 0.25rem 0; font-weight: 600; }
    code { font-size: 0.85em; }
  </style>
CSS
    printf '</head>\n<body>\n<h1>Staging builds of open PRs</h1>\n<ul>\n'
    cat "$index"
    printf '</ul>\n</body>\n</html>\n'
} > "$site/staging/index.html"
