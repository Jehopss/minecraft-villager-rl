package villagerrl;

import java.util.List;

import net.fabricmc.fabric.api.client.gametest.v1.FabricClientGameTest;
import net.fabricmc.fabric.api.client.gametest.v1.context.ClientGameTestContext;
import net.fabricmc.fabric.api.client.gametest.v1.context.TestServerContext;
import net.fabricmc.fabric.api.client.gametest.v1.context.TestSingleplayerContext;
import net.fabricmc.fabric.api.client.gametest.v1.screenshot.TestScreenshotOptions;
import net.minecraft.core.GlobalPos;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.ai.memory.MemoryModuleType;
import net.minecraft.world.entity.npc.villager.Villager;

/**
 * Desa beneran di Minecraft, difoto di jam yang sama dengan policy dan dengan jadwal bawaan. Terakhir ada raid.
 *
 * gradlew runClientGameTest, sekitar 6 menit. Fotonya di build/run/clientGameTest/screenshots, dan keadaan tiap
 * villager dicetak ke log dengan awalan [demo]. Monster nggak muncul sendiri di dunia ini, kecuali waktu raid.
 */
@SuppressWarnings("UnstableApiUsage")
public class VillagerRLDemo implements FabricClientGameTest {
  private static final String CAMERA = "tp @a -14 -42 36 180 28";

  @Override
  public void runTest(ClientGameTestContext context) {
    context.getInput().resizeWindow(2560, 1440);   // bawaannya cuma 854x480, pecah kalau digedein
    context.runOnClient(game -> {
      game.options.renderDistance().set(8);
      game.options.fov().set(35);
      game.options.gamma().set(1.0);
      game.options.vignette().set(false);   // efek ini bikin foto malamnya gelap banget
    });
    try (TestSingleplayerContext world = context.worldBuilder().create()) {
      TestServerContext server = world.getServer();
      server.runCommand("gamerule send_command_feedback false");   // biar nggak ada pesan chat di foto
      server.runCommand("gamemode spectator @a");
      server.runCommand(CAMERA);
      server.runCommand("time set 3000");
      context.waitTicks(100);
      server.runCommand("place structure minecraft:village_plains 0 -60 0");
      context.waitTicks(1800);   // villager cari tempat tidur dan job site dulu
      for (int hour : new int[] {10, 20}) {
        for (boolean on : new boolean[] {true, false}) {
          server.runCommand("gamerule villagerrl:enabled " + on);
          server.runCommand("time set " + (hour * 1000 + 100));
          context.waitTicks(900);
          shoot(context, server, "hour" + hour + (on ? "-policy" : "-vanilla"));
        }
      }
      // Raid: pemain yang kena bad omen masuk desa. Keputusannya harus HIDE, padahal jam 9 biasanya kerja.
      server.runCommand("gamerule villagerrl:enabled true");
      server.runCommand("time set 8100");
      server.runCommand("gamemode creative @a");
      server.runCommand("tp @a -6 -45 -11");
      server.runCommand("effect give @a bad_omen 60");
      context.waitTicks(800);
      server.runCommand("gamemode spectator @a");
      server.runCommand(CAMERA);
      server.runCommand("time set 9100");
      context.waitTicks(100);
      shoot(context, server, "hour9-raid");
    }
  }

  private static void shoot(ClientGameTestContext context, TestServerContext server, String name) {
    context.takeScreenshot(TestScreenshotOptions.of(name).disableCounterPrefix());
    server.runOnServer(game -> {
      List<? extends Villager> adults = game.overworld().getEntities(EntityType.VILLAGER, v -> !v.isBaby());
      for (Villager v : adults) {
        System.out.printf("[demo] %-13s %-21s %-9s job site %s, kasur %s%s%n", name,
            v.getCustomName() == null ? "-" : v.getCustomName().getString(),
            v.getBrain().getActiveNonCoreActivity().map(Object::toString).orElse("-"),
            distance(v, MemoryModuleType.JOB_SITE), distance(v, MemoryModuleType.HOME), v.isSleeping() ? ", tidur" : "");
      }
    });
  }

  private static String distance(Villager v, MemoryModuleType<GlobalPos> place) {
    return v.getBrain().getMemory(place).map(p -> "%.0f blok".formatted(Math.sqrt(p.pos().distToCenterSqr(v.position())))).orElse("-");
  }
}
