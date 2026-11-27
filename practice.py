def sliding_window_variable(s):
     left = 0
     char_map = {}
     max_len = 0
     for right in range(len(s)):
         char_map[s[right]] = char_map.get(s[right], 0) + 1
         while len(char_map) > s: # shrink condition
             char_map[s[left]] -= 1
             if char_map[s[left]] == 0:
                 del char_map[s[left]]
             left += 1
         max_len = max(max_len, right - left + 1)
     return max_len
