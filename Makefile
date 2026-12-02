.PHONY: app dmg ds4-server test clean

app:
	@$(MAKE) -C launcher app

dmg:
	@$(MAKE) -C launcher dmg

ds4-server:
	@$(MAKE) -C ds4 ds4-server

test:
	@$(MAKE) -C launcher test

clean:
	@$(MAKE) -C ds4 clean
	@$(MAKE) -C launcher clean
