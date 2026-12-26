#include <algorithm>
#include <cassert>
#include <deque>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace classics_test {

std::mt19937 rng(1234);

int randint(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); }

std::string random_string(int len, const std::string& alphabet) {
    std::string s;
    for (int i = 0; i < len; i++) s += alphabet[randint(0, alphabet.size() - 1)];
    return s;
}

bool brute_repeated(const std::string& s) {
    int n = s.size();
    for (int d = 1; d < n; d++) {
        if (n % d) continue;
        std::string t;
        for (int i = 0; i < n / d; i++) t += s.substr(0, d);
        if (t == s) return true;
    }
    return false;
}

std::string brute_border(const std::string& s) {
    int n = s.size();
    for (int k = n - 1; k >= 0; k--)
        if (s.substr(0, k) == s.substr(n - k)) return s.substr(0, k);
    return "";
}

bool is_pal(const std::string& s) { return std::equal(s.begin(), s.end(), s.rbegin()); }

int brute_pal_len(const std::string& s) {
    int best = 0, n = s.size();
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j <= n; j++)
            if (is_pal(s.substr(i, j - i))) best = std::max(best, j - i);
    return best;
}

void inorder(TreeNode* u, std::vector<TreeNode*>& out) {
    if (!u) return;
    inorder(u->left, out);
    out.push_back(u);
    inorder(u->right, out);
}

std::vector<std::tuple<TreeNode*, TreeNode*, TreeNode*>> structure(TreeNode* root) {
    std::vector<TreeNode*> nodes;
    inorder(root, nodes);
    std::vector<std::tuple<TreeNode*, TreeNode*, TreeNode*>> out;
    for (auto* x : nodes) out.emplace_back(x, x->left, x->right);
    return out;
}

// Reference for 1185: count days from 1971-01-01, which was a Friday.
std::string ref_day(int day, int month, int year) {
    static const char* const names[] = {"Friday", "Saturday", "Sunday", "Monday",
                                        "Tuesday", "Wednesday", "Thursday"};
    auto leap = [](int y) { return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0; };
    const int len[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    long days = 0;
    for (int y = 1971; y < year; y++) days += leap(y) ? 366 : 365;
    for (int m = 1; m < month; m++) days += len[m - 1] + (m == 2 && leap(year));
    days += day - 1;
    return names[days % 7];
}

}  // namespace classics_test

void test_classics() {
    using namespace classics_test;

    // 169
    assert(majority_element({3, 2, 3}) == 3);
    assert(majority_element({2, 2, 1, 1, 1, 2, 2}) == 2);
    for (int it = 0; it < 3000; it++) {
        int n = randint(1, 30), m = randint(-5, 5);
        int k = n / 2 + 1 + randint(0, n - n / 2 - 1);
        std::vector<int> nums(k, m);
        while ((int)nums.size() < n) nums.push_back(randint(-5, 5));
        std::shuffle(nums.begin(), nums.end(), rng);
        assert(majority_element(nums) == m);
    }

    // 229
    assert(majority_element_ii({3, 2, 3}) == std::vector<int>{3});
    assert(majority_element_ii({1}) == std::vector<int>{1});
    for (int it = 0; it < 5000; it++) {
        int n = randint(1, 20);
        std::vector<int> nums;
        std::map<int, int> cnt;
        for (int i = 0; i < n; i++) {
            int x = randint(0, 3) < 3 ? randint(0, 2) : randint(-3, 5);
            nums.push_back(x);
            cnt[x]++;
        }
        std::vector<int> want;
        for (auto [x, c] : cnt)
            if (c > n / 3) want.push_back(x);
        auto got = majority_element_ii(nums);
        std::sort(got.begin(), got.end());
        assert(got == want);
    }

    // 459
    assert(repeated_substring_pattern("abab") && repeated_substring_pattern_kmp("abab"));
    assert(!repeated_substring_pattern("aba") && !repeated_substring_pattern_kmp("aba"));
    assert(repeated_substring_pattern("abcabcabcabc") && repeated_substring_pattern_kmp("abcabcabcabc"));
    assert(!repeated_substring_pattern("a") && !repeated_substring_pattern_kmp("a"));
    for (int it = 0; it < 5000; it++) {
        std::string s;
        if (randint(0, 1)) {
            s = random_string(randint(1, 16), "ab");
        } else {
            std::string t = random_string(randint(1, 4), "ab");
            for (int r = randint(1, 5); r > 0; r--) s += t;
        }
        bool want = brute_repeated(s);
        assert(repeated_substring_pattern(s) == want);
        assert(repeated_substring_pattern_kmp(s) == want);
    }

    // 1392
    assert(longest_prefix("level") == "l");
    assert(longest_prefix("ababab") == "abab");
    for (int it = 0; it < 3000; it++) {
        std::string s = random_string(randint(1, 25), randint(0, 9) < 7 ? "ab" : "abc");
        assert(longest_prefix(s) == brute_border(s));
    }
    assert(longest_prefix(std::string(100000, 'a')) == std::string(99999, 'a'));

    // 5
    {
        auto r = longest_palindrome("babad");
        assert(r == "bab" || r == "aba");
        assert(longest_palindrome("cbbd") == "bb");
        assert(longest_palindrome("a") == "a");
    }
    for (int it = 0; it < 3000; it++) {
        std::string s = random_string(randint(1, 20), randint(0, 9) < 7 ? "ab" : "abc");
        auto got = longest_palindrome(s);
        assert(is_pal(got) && s.find(got) != std::string::npos);
        assert((int)got.size() == brute_pal_len(s));
    }

    // 99
    {
        std::deque<TreeNode> pool;
        auto* two = &pool.emplace_back(2);
        auto* three = &pool.emplace_back(3, nullptr, two);
        auto* one = &pool.emplace_back(1, three, nullptr);
        recover_tree(one);
        assert(one->val == 3 && three->val == 1 && two->val == 2);
        assert(one->left == three && !one->right && !three->left && three->right == two);
    }
    for (int it = 0; it < 2000; it++) {
        std::deque<TreeNode> pool;  // stable addresses, freed at end of scope
        int n = randint(2, 40);
        std::vector<int> vals(2000);
        for (int i = 0; i < 2000; i++) vals[i] = i - 1000;
        std::shuffle(vals.begin(), vals.end(), rng);
        TreeNode* root = nullptr;
        for (int i = 0; i < n; i++) {
            TreeNode* node = &pool.emplace_back(vals[i]);
            if (!root) {
                root = node;
                continue;
            }
            for (TreeNode* cur = root;;) {
                TreeNode*& next = vals[i] < cur->val ? cur->left : cur->right;
                if (!next) {
                    next = node;
                    break;
                }
                cur = next;
            }
        }
        std::vector<TreeNode*> nodes;
        inorder(root, nodes);
        std::vector<int> before_vals;
        for (auto* x : nodes) before_vals.push_back(x->val);
        auto before = structure(root);
        int a = randint(0, n - 1), b = randint(0, n - 2);
        if (b >= a) b++;
        std::swap(nodes[a]->val, nodes[b]->val);
        recover_tree(root);
        assert(structure(root) == before);
        for (int i = 0; i < n; i++) assert(nodes[i]->val == before_vals[i]);
    }

    // 1185
    assert(day_of_the_week(31, 8, 2019) == "Saturday");
    assert(day_of_the_week(18, 7, 1999) == "Sunday");
    assert(day_of_the_week(15, 8, 1993) == "Sunday");
    {
        auto leap = [](int y) { return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0; };
        const int len[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
        for (int y = 1971; y <= 2100; y++)
            for (int m = 1; m <= 12; m++)
                for (int d = 1; d <= len[m - 1] + (m == 2 && leap(y)); d++)
                    assert(day_of_the_week(d, m, y) == ref_day(d, m, y));
    }
}
