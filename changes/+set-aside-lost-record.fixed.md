A resume no longer reuses a set-aside result whose status record is gone. When a
resume was killed and a cell's record was then lost from both places that held it
(the cell's folder and `working_dir/.mushin/`), the next resume took the result
for one from before mushin kept records and reused it unchecked, so after an edit
an old value could stand among the new ones. The cell now runs again, with the
warning that names a completed cell with no record. So does a cell of a sweep from
before records that mushin 0.23.2 or earlier set aside in a resume that was then
killed, if its folder no longer holds its result: that entry looks the same.
